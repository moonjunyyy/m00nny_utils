# m00nny_utils

여러 프로그램이 같이 쓰는 개인 도구 모음이다. 무거운 일은 C++(벡터 명령어, 필요하면 OpenCL · CUDA)로 하고, Python 은 부르는 곳에만 있다. free-threaded Python(3.13t, 3.14t)에서 GIL 없이 돈다.

## 설치

```sh
uv add "m00nny-utils @ git+https://github.com/moonjunyyy/m00nny_utils@v1.1.0"            # 기본: numpy 만 따라온다
uv add "m00nny-utils[ml] @ git+https://github.com/moonjunyyy/m00nny_utils@v1.1.0"        # torch 와 데이터셋까지
```

저장소에서 바로 쓰려면 `uv sync`(torch 까지는 `uv sync --extra ml`, AMD 는 `rocm`, CPU 만은 `cpu`). Python 3.12 이상.

C++ 부분은 **처음 import 할 때 한 번** 빌드된다. C++20 컴파일러와 CMake 3.18 이상이 있어야 한다. 시스템에서 가져오는 것은 쓰는 부분만 있으면 된다.

| 쓰는 부분 | 시스템 패키지 |
| --- | --- |
| `gui` | GTK 4.10 이상: `libgtk-4-dev`, `gtk4-devel`, `brew install gtk4` |
| `media` (그림 · 소리 · 영상) | FFmpeg 5.1 이상의 개발 패키지 |
| OpenCL · CUDA | 드라이버만. 개발 도구는 없어도 된다 |

## 무엇이 있나

| | 하는 일 |
| --- | --- |
| `util.params` | dataclass 한 벌로 명령줄 인자와 창의 조절판을 함께 만든다 |
| `gui.window`, `gui.picture` | GTK 4 / OpenGL 창(장, 곡선, 조절판), 창 없이 그림 그리기 |
| `waves.outgoing` | 많은 중심에서 나가는 원통파의 합 (scipy 가 있어야 한다) |
| `blocks` | 조밀한 블록으로 된 큰 선형계를 GMRES 로 푼다 |
| `util.imagefile`, `videofile`, `audiofile`, `arrayfile` | 파일을 NumPy 배열이나 텐서로 읽는다. 증강은 `util.augmentation` |
| `system` | 로그(`log`), 스레드 작업(`task_pool`), 폴더 나무(`path_tree`), TLS 통신(`channel`) |
| `util.native_build`, `device/` | 다른 저장소의 C++ 확장을 import 할 때 빌드한다 |
| `[ml]` `torch`, `datasets`, `util.dataloader` | 학습 뼈대, LoRA · 연속 학습, 분산 · 양자화, 추론 서버, 데이터셋 |

## 창 하나

```python
import dataclasses
import numpy as np
from m00nny_utils.gui.window import Window
from m00nny_utils.util.params import param

@dataclasses.dataclass
class Settings:
    waves: float = param(3.0, low=1.0, high=20.0, label="물결")

class Program(Window):
    def changed(self, names):                   # 사용자가 바꾼 것은 이미 self.settings 에 있다
        self.submit("field", self.draw)         # 창과 따로 돈다. 새 요청이 오면 옛 것을 대신한다

    def draw(self):
        x = np.linspace(-np.pi, np.pi, 400)
        self.field(np.sin(self.settings.waves * np.hypot(x[:, None], x)))

program = Program(Settings(), "물결")
program.changed([])
program.run()
```

같은 `Settings` 를 `add_arguments(parser, Settings)` 에 주면 명령줄 인자가 된다.

## 환경 변수

| | |
| --- | --- |
| `M00NNY_DEVICE` | `waves` 와 `blocks` 를 돌릴 곳: `cpu`, `opencl`, `cuda` |
| `LIBM00NNY_SKIP_NATIVE=1` | torch 가 있어도 CUDA 라이브러리를 빌드하지 않는다(macOS, AMD, CPU) |
| `LIBM00NNY_FORCE_REBUILD=1` | C++ 부분을 다시 빌드한다 |
| `LIBM00NNY_LOG_LEVEL`, `LIBM00NNY_LOG_PATH` | 로그의 수준과 파일 |

## 이것을 쓰는 저장소

[flowfield](https://github.com/moonjunyyy/fluidflow)(유체), wavefield(파동). 둘은 이 저장소의 가지가 아니라 **태그**를 받는다. 새 기능이 필요한 변경은 여기서 판을 올려 태그를 붙이고([changelog.md](changelog.md)), 그쪽 `pyproject.toml` 의 `@v1.1.0` 을 올린 뒤 `uv sync` 를 한다.

시험은 `python -m pytest tests`. Python C API 메모는 [docs/python-c-api.md](docs/python-c-api.md).
