import torch
import torch.distributed as dist
from ...system.log import Log
from .collectives import AllGather, AllReduce, all_gather, all_reduce  # noqa: F401
from ..substitution.shard import _part  # noqa: F401

log = Log(name="sharded_modules")


class ShardedEmbedding(torch.nn.Module):
    def __init__(self, embedding: torch.nn.Embedding):
        super().__init__()
        self.num_embeddings = embedding.num_embeddings
        self.embedding_dim = embedding.embedding_dim
        self.padding_idx = embedding.padding_idx
        self.max_norm = embedding.max_norm
        self.norm_type = embedding.norm_type
        self.scale_grad_by_freq = embedding.scale_grad_by_freq

        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.rank = dist.get_rank() if dist.is_initialized() else 0

        if dist.is_initialized():
            self.shard_vocab_size = self.num_embeddings // self.world_size + int(
                self.num_embeddings % self.world_size != 0
            )
            self.min_vocab_num = self.shard_vocab_size * self.rank
            self.max_vocab_num = min(
                self.shard_vocab_size * (self.rank + 1), self.num_embeddings
            )
        else:
            self.shard_vocab_size = None
            self.min_vocab_num = 0
            self.max_vocab_num = self.num_embeddings
        self.weight = torch.nn.Parameter(
            embedding.weight[self.min_vocab_num: self.max_vocab_num]
        )
        # padding_idx is a row of the whole table (nn.Embedding keeps it non-negative); in this part it is that
        # row less the part's first, or no row of the part.
        self.local_padding_idx = None
        if self.padding_idx is not None and self.min_vocab_num <= self.padding_idx < self.max_vocab_num:
            self.local_padding_idx = self.padding_idx - self.min_vocab_num

    def shard_of(self, name: str):
        """The block of the full tensor `name` that this part holds: the rows of its vocabulary (None: the whole)."""
        if self.shard_vocab_size is None:
            return None
        return slice(self.min_vocab_num, self.max_vocab_num)

    def forward(self, input):
        in_range = (input >= self.min_vocab_num) & (input < self.max_vocab_num)
        input = (input - self.min_vocab_num).masked_fill(in_range.logical_not(), 0)
        if self.weight.shape[0] == 0:
            # an empty part (more parts than shares of the vocabulary): it adds nothing to the sum
            output = self.weight.new_zeros(*input.shape, self.embedding_dim)
        else:
            output = torch.nn.functional.embedding(
                input,
                self.weight,
                self.local_padding_idx,
                self.max_norm,
                self.norm_type,
                self.scale_grad_by_freq,
            )
        output = output.masked_fill(in_range.logical_not().unsqueeze(-1), 0)
        if self.shard_vocab_size is not None:
            all_reduce(output, op=dist.ReduceOp.SUM)
        return output

    def extra_repr(self):
        repr = ""
        repr += f"num_embeddings={self.num_embeddings} "
        repr += f"({self.shard_vocab_size} / {self.world_size}), "
        repr += f"embedding_dim={self.embedding_dim}, "
        repr += f"padding_idx={self.padding_idx}, "
        repr += f"max_norm={self.max_norm}, "
        repr += f"norm_type={self.norm_type}, "
        repr += f"scale_grad_by_freq={self.scale_grad_by_freq}"
        return repr


class ShardedLinear(torch.nn.Module):
    def __init__(self, linear: torch.nn.Linear, row_parallel: bool = False):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.bias = linear.bias

        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.rank = dist.get_rank() if dist.is_initialized() else 0

        if dist.is_initialized():
            if row_parallel:
                self.shard_in_features = None
                self.shard_out_features = self.out_features // self.world_size + int(
                    self.out_features % self.world_size != 0
                )
                self.weight = torch.nn.Parameter(
                    linear.weight[
                        self.shard_out_features
                        * self.rank: self.shard_out_features
                        * (self.rank + 1)
                    ]
                )
                if self.bias is not None:
                    self.bias = torch.nn.Parameter(
                        linear.bias[
                            self.shard_out_features
                            * self.rank: self.shard_out_features
                            * (self.rank + 1)
                        ]
                    )
            else:
                self.shard_in_features = self.in_features // self.world_size + int(
                    self.in_features % self.world_size != 0
                )
                self.shard_out_features = None
                self.weight = torch.nn.Parameter(
                    linear.weight[
                        :,
                        self.shard_in_features
                        * self.rank: self.shard_in_features
                        * (self.rank + 1),
                    ]
                )
                if self.bias is not None:
                    self.bias = torch.nn.Parameter(linear.bias)
        else:
            self.shard_in_features = None
            self.shard_out_features = None
            self.weight = torch.nn.Parameter(linear.weight)
            if self.bias is not None:
                self.bias = torch.nn.Parameter(linear.bias)

    def shard_of(self, name: str):
        """The block of the full tensor `name` ("weight" or "bias") that this part holds; None: the whole."""
        if self.shard_out_features is not None:  # rows of the weight, and of the bias
            return _part(self.shard_out_features, self.rank, self.out_features)
        if self.shard_in_features is not None and name == "weight":  # columns of the weight; the bias is whole
            return (slice(None), _part(self.shard_in_features, self.rank, self.in_features))
        return None

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.shard_in_features is not None:
            input = input[
                ...,
                self.shard_in_features
                * self.rank: self.shard_in_features
                * (self.rank + 1),
            ]
            # Each part gives its share of the products; the bias is added once, to their sum.
            output = torch.nn.functional.linear(input, self.weight)
            all_reduce(output, op=dist.ReduceOp.SUM)
            if self.bias is not None:
                output = output + self.bias
            return output
        output = torch.nn.functional.linear(input, self.weight, self.bias)
        if self.shard_out_features is not None:
            output = torch.cat(all_gather(output), dim=-1)
        return output

    def extra_repr(self):
        repr = ""
        if self.shard_in_features is not None:
            repr += f"in_features={self.shard_in_features} * {self.world_size}, "
            repr += f"out_features={self.out_features}, "
        elif self.shard_out_features is not None:
            repr += f"in_features={self.in_features}, "
            repr += f"out_features={self.shard_out_features} * {self.world_size}, "
        else:
            repr += f"in_features={self.in_features}, "
            repr += f"out_features={self.out_features}, "
        repr += f"bias={self.bias is not None}"
        return repr


class ShardedConv1D(torch.nn.Module):
    def __init__(self, conv1d: torch.nn.Conv1d, row_parallel: bool = False):
        super().__init__()
        """
        Sharded 1D Convolutional layer.
        Args:
            conv1d (torch.nn.Conv1d):
                The Conv1d layer to be sharded.

            row_parallel (bool, ignored):
                It is technically possible to shard Conv1D
                in both row and column parallel ways,
                but there is small benefit to shard Conv1D in row parallel way.
                Therefore, this argument is ignored.

        The input channels are split (dimension 1 of the weight, [out, in, k]): each part convolves its channels,
        and the parts' outputs are summed. That needs groups == 1.
        """
        self.in_channels = conv1d.in_channels
        self.out_channels = conv1d.out_channels
        self.kernel_size = conv1d.kernel_size
        self.stride = conv1d.stride
        self.padding = conv1d.padding
        self.dilation = conv1d.dilation
        self.groups = conv1d.groups
        self.bias = conv1d.bias

        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.rank = dist.get_rank() if dist.is_initialized() else 0

        if dist.is_initialized():
            if row_parallel:
                log.warning(
                    "Sharding Conv1D in row parallel way is not recommended. "
                    "The argument 'row_parallel' is ignored."
                )
            if self.groups != 1:
                raise ValueError(f"Sharding Conv1D splits its input channels, which needs groups == 1 "
                                 f"(this one has groups == {self.groups})")
            self.shard_in_channels = self.in_channels // self.world_size + int(
                self.in_channels % self.world_size != 0
            )
            self.shard_out_channels = None
            self.weight = torch.nn.Parameter(
                conv1d.weight[
                    :,
                    self.shard_in_channels
                    * self.rank: self.shard_in_channels
                    * (self.rank + 1),
                ]
            )
            if self.bias is not None:
                self.bias = torch.nn.Parameter(conv1d.bias)
        else:
            self.shard_in_channels = None
            self.shard_out_channels = None
            self.weight = torch.nn.Parameter(conv1d.weight)
            if self.bias is not None:
                self.bias = torch.nn.Parameter(conv1d.bias)

    def shard_of(self, name: str):
        """The block of the full tensor `name` that this part holds: its input channels of the weight; the bias
        is whole (None: the whole)."""
        if self.shard_in_channels is not None and name == "weight":
            return (slice(None), _part(self.shard_in_channels, self.rank, self.in_channels))
        return None

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.shard_in_channels is not None:
            # the channel dimension is the second from the end, with a batch or without
            input = input[
                ...,
                self.shard_in_channels
                * self.rank: self.shard_in_channels
                * (self.rank + 1),
                :,
            ]
            weight = self.weight
            if weight.shape[1] == 0:
                # an empty part (more parts than shares of the channels): one channel of zeros, so that it adds
                # zeros of the output's shape to the sum
                input = input.new_zeros(*input.shape[:-2], 1, input.shape[-1])
                weight = weight.new_zeros(weight.shape[0], 1, *weight.shape[2:])
            output = torch.nn.functional.conv1d(
                input, weight, None, self.stride, self.padding, self.dilation, self.groups,
            )
            all_reduce(output, op=dist.ReduceOp.SUM)
            if self.bias is not None:
                output = output + self.bias.view(-1, 1)
            return output
        output = torch.nn.functional.conv1d(
            input,
            self.weight,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )
        if self.shard_out_channels is not None:
            output = torch.cat(all_gather(output), dim=1)
        return output


class ShardedConv2D(torch.nn.Module):
    def __init__(self, conv2d: torch.nn.Conv2d, row_parallel: bool = False):
        super().__init__()
        """
        Sharded 2D Convolutional layer.
        Args:
            conv2d (torch.nn.Conv2d):
                The Conv2d layer to be sharded.

            row_parallel (bool, ignored):
                It is technically possible to shard Conv2D
                in both row and column parallel ways,
                but there is small benefit to shard Conv2D in row parallel way.
                Therefore, this argument is ignored.

        The input channels are split (dimension 1 of the weight, [out, in, kh, kw]): each part convolves its
        channels, and the parts' outputs are summed. That needs groups == 1.
        """
        self.in_channels = conv2d.in_channels
        self.out_channels = conv2d.out_channels
        self.kernel_size = conv2d.kernel_size
        self.stride = conv2d.stride
        self.padding = conv2d.padding
        self.dilation = conv2d.dilation
        self.groups = conv2d.groups
        self.bias = conv2d.bias

        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.rank = dist.get_rank() if dist.is_initialized() else 0

        if dist.is_initialized():
            if row_parallel:
                log.warning(
                    "Sharding Conv2D in row parallel way is not recommended. "
                    "The argument 'row_parallel' is ignored."
                )
            if self.groups != 1:
                raise ValueError(f"Sharding Conv2D splits its input channels, which needs groups == 1 "
                                 f"(this one has groups == {self.groups})")
            self.shard_in_channels = self.in_channels // self.world_size + int(
                self.in_channels % self.world_size != 0
            )
            self.shard_out_channels = None
            self.weight = torch.nn.Parameter(
                conv2d.weight[
                    :,
                    self.shard_in_channels
                    * self.rank: self.shard_in_channels
                    * (self.rank + 1),
                ]
            )
            if self.bias is not None:
                self.bias = torch.nn.Parameter(conv2d.bias)
        else:
            self.shard_in_channels = None
            self.shard_out_channels = None
            self.weight = torch.nn.Parameter(conv2d.weight)
            if self.bias is not None:
                self.bias = torch.nn.Parameter(conv2d.bias)

    def shard_of(self, name: str):
        """The block of the full tensor `name` that this part holds: its input channels of the weight; the bias
        is whole (None: the whole)."""
        if self.shard_in_channels is not None and name == "weight":
            return (slice(None), _part(self.shard_in_channels, self.rank, self.in_channels))
        return None

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.shard_in_channels is not None:
            # the channel dimension is the third from the end, with a batch or without
            input = input[
                ...,
                self.shard_in_channels
                * self.rank: self.shard_in_channels
                * (self.rank + 1),
                :,
                :,
            ]
            weight = self.weight
            if weight.shape[1] == 0:
                # an empty part (more parts than shares of the channels): one channel of zeros, so that it adds
                # zeros of the output's shape to the sum
                input = input.new_zeros(*input.shape[:-3], 1, *input.shape[-2:])
                weight = weight.new_zeros(weight.shape[0], 1, *weight.shape[2:])
            output = torch.nn.functional.conv2d(
                input, weight, None, self.stride, self.padding, self.dilation, self.groups,
            )
            all_reduce(output, op=dist.ReduceOp.SUM)
            if self.bias is not None:
                output = output + self.bias.view(-1, 1, 1)
            return output
        output = torch.nn.functional.conv2d(
            input,
            self.weight,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )
        if self.shard_out_channels is not None:
            output = torch.cat(all_gather(output), dim=1)
        return output
