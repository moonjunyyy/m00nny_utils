"""MetaCache: the engine's cache — a transformers Cache whose layers keep each row's keys in slots with their
positions and give the attention MetaTensors, so that rows holding different numbers of tokens (the sessions of a
batch) are computed in one forward.

A full layer keeps every token in the slot of its position (its buffer grows by doubling). A sliding layer of
window W keeps a ring of W slots, the token of position p in slot p mod W: the slots a query of position p needs
(p - W < k <= p) are always there, and the positions tell the attention which slot holds what (the keys carry
their rotary positions already, so the order of the slots does not matter). A call of T > 1 tokens (a prefill)
sees what the ring holds and all T new keys at once, and the ring then keeps the last W of them.

A layer may hold a prompt: P slots fixed at the front of its buffer (the tokens' slots come after them), whose keys
and values are written by set_prompt() and seen by every query whatever its position and the window (their
position is PROMPT); prompt_on() turns each of them on or off for each row (off: position -1, seen by none). The
prompt is the layer's own, kept with its tokens (moved, pushed to disk, stacked and unstacked with them). Its slots
are fixed: a layer that holds tokens takes new keys and values for the same P slots (their tokens were computed
with the earlier ones: the change holds for the tokens that come after it), not another number of them.

Which layers slide, and their windows, come from the model's own cache (for a transformers model, the Cache its
config describes); a model without that gets full layers. stack() makes one batch of several caches (each row a
session; rows of fewer prompt slots get empty ones), unstack() gives each row back as a cache of its own.
"""
import torch
from transformers.cache_utils import Cache, CacheLayerMixin

from ..substitution.meta_tensor import PROMPT, MetaTensor


class MetaLayer(CacheLayerMixin):
    is_compileable = False
    is_croppable = True

    def __init__(self, window=None):
        super().__init__()
        self.window = window
        self.is_sliding = window is not None
        self.positions = None  # (B, C): the position of each slot, -1 empty, PROMPT a prompt's (seen by all)
        self.count = None      # (B,): the tokens each row holds (the next position)
        self.prompt = 0        # the prompt slots at the front of the buffer

    def lazy_initialization(self, key_states, value_states):
        rows, heads = key_states.shape[:2]
        slots = self.prompt + (self.window if self.window is not None else 0)
        self.keys = key_states.new_zeros(rows, heads, slots, key_states.shape[-1])
        self.values = value_states.new_zeros(rows, value_states.shape[1], slots, value_states.shape[-1])
        self.positions = torch.full((rows, slots), -1, dtype=torch.long, device=key_states.device)
        self.count = torch.zeros(rows, dtype=torch.long, device=key_states.device)
        self.dtype, self.device = key_states.dtype, key_states.device
        self.is_initialized = True

    def _grow(self, need):
        slots = self.keys.shape[2]
        if need <= slots:
            return
        new = max(need, 2 * slots, 16)
        pad = new - slots
        self.keys = torch.cat([self.keys, self.keys.new_zeros(*self.keys.shape[:2], pad, self.keys.shape[3])], 2)
        self.values = torch.cat([self.values, self.values.new_zeros(*self.values.shape[:2], pad,
                                                                  self.values.shape[3])], 2)
        self.positions = torch.cat([self.positions, self.positions.new_full((self.positions.shape[0], pad), -1)], 1)

    @staticmethod
    def _write(buffer, slots, states):
        # states (B, H, T, D) into buffer (B, H, C, D) at slots (B, T)
        index = slots[:, None, :, None].expand(states.shape)
        buffer.scatter_(2, index, states)

    def update(self, key_states, value_states, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        new = key_states.shape[2]
        queries = self.count[:, None] + torch.arange(new, device=self.count.device)  # (B, T)
        P = self.prompt
        if self.window is None:
            need = P + int((self.count + new).max())
            self._grow(need)
            self._write(self.keys, P + queries, key_states)
            self._write(self.values, P + queries, value_states)
            self.positions.scatter_(1, P + queries, queries)
            self.count = self.count + new
            keys, values, positions = self.keys[:, :, :need], self.values[:, :, :need], self.positions[:, :need]
        elif new == 1:
            slots = P + queries % self.window
            self._write(self.keys, slots, key_states)
            self._write(self.values, slots, value_states)
            self.positions.scatter_(1, slots, queries)
            self.count = self.count + 1
            keys, values, positions = self.keys, self.values, self.positions
        else:
            # this call sees what the ring holds and every new key; the ring keeps the last W of them
            keys = torch.cat([self.keys, key_states], 2)
            values = torch.cat([self.values, value_states], 2)
            positions = torch.cat([self.positions, queries], 1)
            kept = slice(max(0, new - self.window), new)
            slots = P + queries[:, kept] % self.window
            self._write(self.keys, slots, key_states[:, :, kept])
            self._write(self.values, slots, value_states[:, :, kept])
            self.positions.scatter_(1, slots, queries[:, kept])
            self.count = self.count + new
        return (MetaTensor(keys, positions, queries, self.window),
                MetaTensor(values, positions, queries, self.window))

    def get_seq_length(self) -> int:
        return int(self.count.max()) if self.is_initialized and self.count.numel() else 0

    def get_max_length(self) -> int:
        return -1

    def get_mask_sizes(self, query_length) -> tuple[int, int]:
        # The model's mask is not used with MetaTensors (their positions decide), but the length it is made for is
        # the length update() gives: a model that takes keys longer than its queries for padding of a cache it
        # expects to be in order (and cuts them) must see that they are not.
        query_length = query_length if isinstance(query_length, int) else int(query_length.shape[0])
        if self.window is None:
            return self.prompt + self.get_seq_length() + query_length, 0
        return self.prompt + (self.window + query_length if query_length > 1 else self.window), 0

    def crop(self, tokens):
        """Remove `tokens` from the end (a negative count is the same); a sliding layer whose window no longer
        holds what the shorter length needs raises ValueError."""
        if not self.is_initialized:
            return
        remove = -tokens if tokens < 0 else tokens
        length = self.count - remove
        if (length < 0).any():
            raise ValueError(f"crop of {remove} tokens from {self.count.tolist()}")
        if self.window is not None:
            # the shorter length needs positions from length - W + 1 on; the ring holds them from count - W on
            needed = (length - self.window + 1).clamp(min=0)
            held = (self.count - self.window).clamp(min=0)
            if (needed < held).any():
                raise ValueError(f"a sliding layer of window {self.window} holding {self.count.tolist()} tokens "
                                 f"cannot be cropped by {remove}: the earlier tokens are gone")
        self.positions = torch.where(self.positions >= length[:, None], -1, self.positions)
        self.count = length

    def reset(self):
        """No tokens held; the prompt stays."""
        if self.is_initialized:
            P = self.prompt
            self.keys[:, :, P:].zero_()
            self.values[:, :, P:].zero_()
            self.positions[:, P:].fill_(-1)
            self.count.zero_()

    # ── the prompt ──

    def set_prompt(self, keys, values, on=None):
        """The prompt's keys and values (B or 1, heads, P, D), or (heads, P, D), written into its P slots and turned
        on (or as `on` says: prompt_on). A layer that holds nothing yet makes its buffer for them; one that holds
        tokens takes them for the same P slots only."""
        if keys.dim() == 3:
            keys, values = keys[None], values[None]
        if keys.shape[:3] != values.shape[:3]:
            raise ValueError(f"prompt keys {tuple(keys.shape)} and values {tuple(values.shape)} of different slots")
        P = keys.shape[2]
        if not self.is_initialized:
            self.prompt = P
            self.lazy_initialization(keys[:, :, :0], values[:, :, :0])
        elif P != self.prompt:
            if int(self.count.max()) if self.count.numel() else 0:
                raise ValueError(f"a layer holding tokens has {self.prompt} prompt slots, not {P}: its tokens "
                                 "were computed with those")
            rows = self.count.shape[0]
            self.prompt = P
            self.lazy_initialization(self.keys.new_zeros(rows, self.keys.shape[1], 0, self.keys.shape[3]),
                                     self.values.new_zeros(rows, self.values.shape[1], 0, self.values.shape[3]))
        rows = self.keys.shape[0]
        self.keys[:, :, :P] = keys.to(self.keys).expand(rows, -1, -1, -1)
        self.values[:, :, :P] = values.to(self.values).expand(rows, -1, -1, -1)
        self.prompt_on(True if on is None else on)

    def prompt_on(self, on):
        """Which prompt slots each row sees: a bool, (P,) or (B, P); off is seen by no query."""
        if not self.prompt:
            return
        on = torch.as_tensor(on, dtype=torch.bool, device=self.positions.device)
        on = on.expand(self.positions.shape[0], self.prompt)
        self.positions[:, :self.prompt] = torch.where(on, PROMPT, -1)

    # ── batches ──

    def _rows(self):
        return self.count.shape[0] if self.is_initialized else 0

    def _used(self):
        # the tokens' slots in use (after the prompt's)
        if self.window is not None:
            return self.window
        return int(self.count.max()) if self._rows() else 0

    def _parts(self, name, P, slots, fill=0):
        # the prompt's slots padded to P and the tokens' to `slots`, one after the other
        t, dim = getattr(self, name), (1 if name == "positions" else 2)
        front = t.narrow(dim, 0, self.prompt)
        back = t.narrow(dim, self.prompt, self._used())
        return torch.cat([_pad(front, P, dim, fill), _pad(back, slots, dim, fill)], dim)

    @classmethod
    def stack(cls, layers):
        out = cls(layers[0].window)
        live = [layer for layer in layers if layer.is_initialized]
        if len(live) != len(layers):
            raise ValueError("stack of a layer that holds nothing yet")
        P = max(layer.prompt for layer in layers)
        slots = max(layer._used() for layer in layers)
        out.prompt = P
        out.keys = torch.cat([layer._parts("keys", P, slots) for layer in layers], 0)
        out.values = torch.cat([layer._parts("values", P, slots) for layer in layers], 0)
        out.positions = torch.cat([layer._parts("positions", P, slots, -1) for layer in layers], 0)
        out.count = torch.cat([layer.count for layer in layers], 0)
        out.dtype, out.device, out.is_initialized = layers[0].dtype, layers[0].device, True
        return out

    def row(self, i):
        out = type(self)(self.window)
        n = int(self.count[i])
        used = self.prompt + (self.window if self.window is not None else n)
        out.prompt = self.prompt
        out.keys = self.keys[i:i + 1, :, :used].clone()
        out.values = self.values[i:i + 1, :, :used].clone()
        out.positions = self.positions[i:i + 1, :used].clone()
        out.count = self.count[i:i + 1].clone()
        out.dtype, out.device, out.is_initialized = self.dtype, self.device, True
        return out


def _pad(t, size, dim, value=0):
    if t.shape[dim] == size:
        return t
    shape = list(t.shape)
    shape[dim] = size - t.shape[dim]
    return torch.cat([t, t.new_full(shape, value)], dim)


class MetaCache(Cache):
    """Layers of MetaLayer, one window (None: full) a layer."""

    def __init__(self, windows=None):
        self.windows = None if windows is None else list(windows)
        if windows is None:
            super().__init__(layer_class_to_replicate=MetaLayer)
        else:
            super().__init__(layers=[MetaLayer(w) for w in windows])

    @classmethod
    def for_model(cls, model):
        """The windows of the model's own cache: for a transformers model, the layers its config describes."""
        config = getattr(model, "config", None)
        if config is None:
            return cls()
        from transformers.cache_utils import DynamicCache
        try:
            own = DynamicCache(config=config)
        except Exception:
            return cls()
        if not own.layers:
            return cls()
        return cls([getattr(layer, "sliding_window", None) if getattr(layer, "is_sliding", False) else None
                    for layer in own.layers])

    def crop(self, tokens):
        for layer in self.layers:
            layer.crop(tokens)

    def set_prompt(self, layer, keys, values, on=None):
        """The prompt of layer `layer` (MetaLayer.set_prompt)."""
        self.layers[layer].set_prompt(keys, values, on)

    def prompt_on(self, layer, on):
        """Which prompt slots of layer `layer` each row sees (MetaLayer.prompt_on)."""
        self.layers[layer].prompt_on(on)

    @classmethod
    def stack(cls, caches):
        """One batch of the caches' rows, in order (each cache keeps its tensors: the batch copies them)."""
        out = cls(caches[0].windows)
        out.layers = [MetaLayer.stack([c.layers[i] for c in caches]) for i in range(len(caches[0].layers))]
        return out

    def unstack(self):
        """Each row as a cache of its own."""
        rows = self.layers[0]._rows() if self.layers else 0
        caches = []
        for i in range(rows):
            c = type(self)(self.windows)
            c.layers = [layer.row(i) for layer in self.layers]
            caches.append(c)
        return caches
