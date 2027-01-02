# m00nny_utils

여러 프로그램이 같이 쓰는 개인 도구 모음이다. 무거운 일은 C++(벡터 명령어, 필요하면 OpenCL · CUDA)로 하고, Python 은 부르는 곳에만 있다. free-threaded Python(3.13t, 3.14t)에서 GIL 없이 돈다.

## 설치

```sh
uv add "m00nny-utils @ git+https://github.com/moonjunyyy/m00nny_utils@v1.2.0"            # 기본: numpy 만 따라온다
uv add "m00nny-utils[ml] @ git+https://github.com/moonjunyyy/m00nny_utils@v1.2.0"        # torch 와 데이터셋까지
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
| `simulator` | 장면을 계산해 보여 주는 프로그램의 공통 틀(아래) |
| `util.params` | dataclass 한 벌로 명령줄 인자와 창의 조절판을 함께 만든다 |
| `gui.window`, `gui.picture` | GTK 4 / OpenGL 창(장, 곡선, 조절판), 창 없이 그림 그리기 |
| `waves.outgoing` | 많은 중심에서 나가는 원통파의 합 (scipy 가 있어야 한다) |
| `blocks` | 조밀한 블록으로 된 큰 선형계를 GMRES 로 푼다 |
| `util.imagefile`, `videofile`, `audiofile`, `arrayfile` | 파일을 NumPy 배열이나 텐서로 읽는다. 증강은 `util.augmentation` |
| `system` | 로그(`log`), 스레드 작업(`task_pool`), 폴더 나무(`path_tree`), TLS 통신(`channel`) |
| `util.devices` | 풀이마다 CPU 와 카드, 배정밀도와 단정밀도 가운데 고른다 |
| `util.native_build`, `device/` | 다른 저장소의 C++ 확장을 import 할 때 빌드한다 |
| `[ml]` `algorithm` | k-평균, t-SNE, 브라운 경로(`Brownian`) |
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

## 시뮬레이터

창의 배치와 쓰는 방식이 정해져 있고, 프로그램은 **무엇을 계산하는지**만 말한다. 장면은 글 한 벌이고, 그림 위에 그린 것 · 끌어다 놓은 파일 · 예 · 슬라이더가 모두 그 글의 줄이 된다.

```python
import dataclasses
import sys
import numpy as np
from m00nny_utils.simulator import program
from m00nny_utils.simulator.program import Example, Simulator, View
from m00nny_utils.util.params import param

EXAMPLES = {"one": Example("하나", "wall circle at 50% 50% size 0.2\nwaves 4\n"), "own": Example("내 것", "")}
VIEWS = {"height": View("높이", "물 높이", "낮음", "", "높음")}

@dataclasses.dataclass
class Settings:
    example: str = program.begin_with(EXAMPLES)
    show: str = program.look_at(VIEWS)
    waves: float = param(4.0, low=1.0, high=9.0, label="물결")
    tool: str = program.draw_with(Simulator.TOOLS)
    scene: str = program.scene()

class Ripple(Simulator):
    NAME, TITLE, FIRST = "ripple", "물결", "one"
    EXAMPLES, VIEWS, Settings = EXAMPLES, VIEWS, Settings

    def play(self, settings, scene, before):            # 새로 볼 것이 생길 때마다 (상태, 지난 시간) 을 낸다
        yield (scene, settings.waves), 0.0

    def picture(self, state, settings, fine):           # [위로][오른쪽으로]
        scene, waves = state
        x = (np.arange(300) + 0.5) / 300
        return sum(np.sin(2 * np.pi * waves * np.hypot(x - a, x[:, None] - b)) for a, b in map(scene.middle, scene.items))

sys.exit(Ripple().main())                               # 창, 또는 --picture / --table 로 파일
```

- 장면의 말을 늘리려면 `simulator.scene.Scene` 을 이어 만든다(`SHAPED`, `WORDS`, `FORMULAS`, `lead`, `other`). 놓인 것은 자리마다의 몫(`share`)이나 윤곽(`outline`)으로 얻는다.
- `GROUPS = {"shape": ("1  형상", "한 문장"), ..}` 를 두고 설정에 `group="shape"` 를 적으면 왼쪽에 단계가 생긴다. `group="bar"` 는 그림 위의 단추다.
- 단위: 설정은 `param(unit="µm")`, 색은 `View(unit="V")`, 자는 `unit()`, 곡선의 축은 `axes()`. 누른 자리는 `clicked`.
- 장면이 "어디부터 어디까지 무엇" 인 스크립트면 `simulator.deck.Deck` 을 이어 만든다: `size`, `region`, `circle`, `polygon`, `cylinder`, `drawing`, `tilt` 와 틀린 줄 찾기, 그림 위에서 끈 것을 스크립트 한 줄로 바꾸기가 들어 있다. 이름표는 `labels`.
- 그런 장면에 도구 `select` 를 두면 그림 위의 것을 고르고 끌어 옮기고 늘이고 돌리고 복제한다(`simulator.hand`). 고치는 것은 언제나 스크립트의 수이고(`simulator.edit.Editor`), 식으로 적은 자리에는 옮긴 만큼을 더한다: `5*i - 10` → `5*i - 8`.
- 자기 말의 설명은 `HELP = {"wind": Help('wind(‹200›)', "들어오는 바람", ..)}` 와 `tell(이름)` 이다. 자동완성, 인자 설명, 넣기 메뉴가 여기서 나온다. 모두 있어야 하는 것은 아니다.
- 움직이는 부품은 `WORDS` 에 `action` 을 더하고, `push(state, scene, name)` 에서 `simulator.action.Motion` 을 누르고, `motion` 으로 돌려준다. 단추와 키는 창이 만든다.
- 등고선 같은 그림 위의 선은 `outlines` 가 `simulator.lines` 로 만든다.
- 곡선이 그림과 함께 나오면 `curves`, 따로 오래 걸리면 `trace` 를 쓴다. 흐르는 알갱이는 `flow`, 곡선을 눌렀을 때는 `picked`.
- `simulator.trial` 의 `use(프로그램, 설정, 사용자)` 는 보이지 않는 화면에서 창을 써 본다.

## 창

창은 판(스크립트, 속성, 그림, 곡선, 프로그램에 따라 모델과 기록)과 메뉴, 도구줄로 되어 있다. 판의 제목을 끌어 다른 판의 가장자리에 놓으면 그쪽에 나란히 놓이고, 가운데에 놓으면 겹친다. 몇 번이든 나눌 수 있다. 제목 줄 끝의 ▾ 에서 자리를 고르거나, 창 안의 작은 창이나 따로 뜬 창으로 떼거나, 감춘다. 감춘 것은 **보기 → 판** 에서 다시 켜고, **설정 → 창 배치** 의 `처음 배치로` 가 모두 되돌린다.

**모델** 판이 있는 프로그램에서는 스크립트에 적힌 것이 트리로 나오고, 고른 것의 값을 **속성** 판의 칸에서 고치면 스크립트의 그 줄이 바뀐다. 배치, 열려 있던 파일, 저장하지 않은 글은 다음에 켤 때 그대로 돌아온다(`~/.config/m00nny`, 바꾸려면 `M00NNY_STATE`).

### 설정 창

**편집 → 설정**(Ctrl+,). 이 컴퓨터와 쓰는 사람의 것이라 스크립트에 적히지 않는다.

| | |
| --- | --- |
| 계산 | 장치(CPU, 그리고 찾은 카드)와 정밀도. 처음에는 CPU 이고 저절로 바뀌지 않는다. 카드가 안 보이면 까닭이 나온다 |
| 화면 | 테마, 글꼴, 단추에 이름 |
| 스크립트 편집기 | 쓰는 대로 실행, Vim 키, 파일 · 조각 목록, 글자 크기와 글꼴 |
| 창 배치 | 처음 배치로 |

스크립트에 `compute(precision="double")` 이나 `compute(device="opencl")` 을 적으면 그 스크립트는 그것을 따른다. 명령줄의 `--device`, `--digits` 가 그보다 먼저다.

### 스크립트 쓰기

| | |
| --- | --- |
| 무엇을 쓸 수 있나 | **넣기** 메뉴에 모든 말이 설명과 함께 있다. 고르면 채울 자리가 있는 한 줄이 들어오고 Tab 으로 다음 자리에 간다. 쓰는 중에는 Ctrl+Space 가 그 자리에 올 수 있는 말 · 재료 · 이름을 보이고, 아래 줄이 지금 쓰는 인자를 짚는다 |
| 틀린 곳 | 실행하지 않아도 줄 번호 옆이 빨개지고 아래에 까닭이 나온다 |
| 나눠 쓰기 | `from posts import ring` 이나 `import posts`: 옆에 있는 `posts.py` 를 가져온다. 그 안에서도 `region` 같은 말을 그대로 쓴다. 탭에 열려 있으면 저장하지 않은 글이 쓰인다 |
| 통째로 놓기 | `place("block.py", at=(4, 1))`: 다른 스크립트가 만든 것을 그만큼 옮겨 놓는다. 그 파일의 `size` 는 무시된다 |
| 조각 | `# %% 이름` 줄부터 다음 `# %%` 까지. 옆의 목록(Ctrl+B)에서 끄고(`# %% [off] 이름`), 접고, **파일 → 조각을 파일로 내보내기** 로 떼어 낸다. 떼어 낸 자리에는 가져오는 줄이 남는다 |
| 쓸 말을 모를 때 | 빈 줄에 하고 싶은 것을 적는다: `벽`, `바람`, `voltage`. 그 일을 하는 말이 나온다. 모델의 **스크립트에 쓰는 말** 에는 모든 말이 있고 누르면 들어간다 |
| 무엇을 어떤 색으로 | `view("speed", colors="viridis", most=200)`. **결과** 의 속성과 같은 것이라 어느 쪽에서 고쳐도 따라온다 |
| Vim 키 | **설정 → 스크립트 편집기**. 밖의 편집기(nvim 등)로 열어 저장해도 창이 따라온다 |
| 실행 | Ctrl+Enter, F5. `size` 가 없는 파일(모듈)에서 누르면 ▶ 표시된 파일이 실행된다. 설정의 **쓰는 대로 실행** 을 켜면 맞는 글이 될 때마다 돈다 |

### 값을 바꿔 가며 그래프로

```python
h = sweep("높이", 2, 14, 13, unit="µm")                       # 어디부터, 어디까지, 몇 개. 목록 [2, 4, 8] 이나 log=True 도 된다
gap = sweep("오목 깊이", [0.1, 0.3, 0.45], unit="µm")          # 둘째 것은 값마다 선 하나
measure("charge")                                              # 프로그램이 아는 값. 적지 않으면 알아서 하나를 고른다
measure("끝 바로 위", lambda s: s.field(0.45, h + 0.1), unit="V/µm")     # 내가 정하는 값
```

`h` 를 그냥 수처럼 쓰면 된다. 곡선 판이 이 그래프로 바뀌고, 한 점이 풀릴 때마다 이어진다. 그래프를 누르면 그 값의 그림이 위에 나온다. 단위가 다른 것을 함께 재면 각각 가장 큰 값에 대한 비로 그리고 그 값을 이름 옆에 적는다. 풀리지 않는 값은 건너뛰고 몇 개인지 축에 적는다. **파일 → 곡선을 CSV 로 내보내기**, 또는 창 없이 `--table a.csv`.

스크립트는 그냥 실행되는 파이썬이다. 모르는 사람의 파일은 읽어 보고 연다. 틀린 곳을 찾느라 쓰는 동안에도 실행된다.

## 환경 변수

| | |
| --- | --- |
| `M00NNY_DEVICE` | 풀이를 돌릴 곳: `cpu`(기본), `cuda`, `mps`(맥의 Metal, 단정밀도만), `opencl`. 창에서는 설정, `compute(..)`, `--device` 가 정한다 |
| `M00NNY_PRECISION` | 그 정밀도: `auto`(풀이마다 맞다고 확인한 것), `double`, `single`. 명령줄은 `--digits` |
| `M00NNY_LANG` | 프로그램이 쓰는 말: `ko`, `en`(없으면 시스템의 말) |
| `M00NNY_STATE` | 창이 배치와 열린 파일을 적어 두는 폴더. 비우면 아무것도 적지 않는다 |
| `M00NNY_PLAIN_DIALOGS=1` | GTK 의 파일 창 대신 경로를 적는 칸을 쓴다 |
| `LIBM00NNY_SKIP_NATIVE=1` | torch 가 있어도 CUDA 라이브러리를 빌드하지 않는다(macOS, AMD, CPU) |
| `LIBM00NNY_FORCE_REBUILD=1` | C++ 부분을 다시 빌드한다 |
| `LIBM00NNY_LOG_LEVEL`, `LIBM00NNY_LOG_PATH` | 로그의 수준과 파일 |

## 이것을 쓰는 저장소

[flowfield](https://github.com/moonjunyyy/fluidflow)(유체), [wavefield](https://github.com/moonjunyyy/wavefield)(파동). 둘 다 `simulator` 의 구현이다. 둘은 이 저장소의 가지가 아니라 **태그**를 받는다. 새 기능이 필요한 변경은 여기서 판을 올려 태그를 붙이고([changelog.md](changelog.md)), 그쪽 `pyproject.toml` 의 `@v1.8.1` 을 올린 뒤 `uv sync` 를 한다.

시험은 `python -m pytest tests`. Python C API 메모는 [docs/python-c-api.md](docs/python-c-api.md).
