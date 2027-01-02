# 바뀐 것

판은 `큰.가운데.작은` 이다. 있던 것을 부르는 법이 달라지면 큰 수, 새로 할 수 있는 일이 생기면 가운데, 고치기만 했으면 작은 수를 올린다.
`pyproject.toml` 과 `m00nny_utils/__init__.py` 의 `__version__` 을 함께 올리고(시험이 맞춰 본다), 여기에 적고, `v1.1.0` 처럼 태그를 붙인다. 쓰는 저장소는 가지가 아니라 태그를 받는다.

## 1.13.0

- 장치에 **Metal**(`mps`): 맥의 그래픽에서 푼다. `util.devices`, 설정 창, `compute(device="mps")`, `--device mps`. Metal 에는 배정밀도가 없어 단정밀도로만 풀고, 배정밀도라야 하는 풀이는 CPU 에 남는다. 커널은 따로 쓰지 않는다: 하나로 쓴 글을 Metal 의 말로 옮겨(`device/metal.cpp`) 그 자리에서 컴파일한다. Xcode 는 없어도 된다.
- `python -m m00nny_utils.util.devices`: 이 컴퓨터에 무엇이 있는지.
- 맥이 없는 곳에서는 Metal 을 흉내내는 것(`tests/fake_metal.cpp`)으로 그 글을 그대로 컴파일해 돌려 본다.

## 1.12.0

- **달라진 것**: 장치는 고르기만 한다. 고르지 않으면 늘 CPU 이고, 일의 크기를 보고 카드로 옮겨 가는 일은 없다(`M00NNY_DEVICE` 의 `auto` 도 없어졌다). 고른 카드에서 풀 수 없는 풀이는 CPU 에서 풀고 기록에 남긴다. 고른 카드가 없으면 까닭을 말하고 멈춘다.
- 설정 창(편집 → 설정, Ctrl+,): 계산(장치, 정밀도), 화면(테마, 글꼴), 스크립트 편집기(Vim 키, 쓰는 대로 실행, 글자 크기), 창 배치. 메뉴에 흩어져 있던 것을 옮겼다.
- 스크립트의 `compute(precision="double", device="opencl")`: 그 스크립트만 그렇게 푼다. 명령줄, 스크립트, 설정 창의 차례로 따른다. 모델의 **계산** 에서도 고른다.
- 화면을 덜었다: 도구줄은 늘 쓰는 것만, 단추는 그림만(이름은 포인터를 대면 나오고 설정에서 켠다), 판의 단추 셋(▣ ↗ ×)은 ▾ 메뉴 하나로, 스크립트 옆의 목록은 감춘 채로(Ctrl+B), 그림이 가장 넓게. 트리 아래의 판은 이름이 **속성** 이 되었다. 예전에 기억한 배치는 쓰지 않는다.
- 고침: 탭을 닫거나 새 파일을 열어 스크립트가 비면 모델 트리가 오류를 냈다. 빈 스크립트에서도 트리의 모든 칸을 누르고 더할 수 있다.
- 고침: 트리에서 **다른 스크립트** 나 그림 파일을 더하면 오류가 났다. 파일을 묻는다.

## 1.11.0

- `util.devices`: 풀이가 어디서 돌지 고른다. 기기는 `auto` · `cpu` · `cuda` · `opencl`, 정밀도는 `auto` · `double` · `single`. `auto` 는 그래픽카드가 있고, 그 풀이의 커널이 있고, 일이 오갈 만큼 클 때만 카드로 가고 나머지는 CPU 에서 푼다. 풀이를 부르는 쪽은 몰라도 된다. 직접 고른 것이 안 되는 조합이면 까닭을 말하고 멈추며, 자릿수를 말없이 줄이지 않는다.
- 창: 실행 → 계산하는 곳, 정밀도. 바꾸면 있던 것을 거기서 이어 계산하고, 어디로 옮겼는지 기록에 남는다. 명령줄은 `--device`, `--digits`, 환경변수는 `M00NNY_DEVICE`, `M00NNY_PRECISION`.
- `blocks` 와 `waves` 도 `auto` 면 스스로 고른다(전에는 `M00NNY_DEVICE` 를 적어야 카드로 갔다).
- `device/on_card.h`: 카드에 올린 배열을 이름으로 쓰고, 32비트와 64비트 커널을 같은 코드로 부른다. `device.h` 에 `R(0.5)`, `FUNCTION`, 일부만 읽기, 카드마다 배정밀도가 되는지.
- 고침: OpenCL 을 CPU 로 돌릴 때 지역 변수가 큰 커널이 스레드의 스택을 넘기던 것.

## 1.10.1

- 고침: 긴 줄이 접히는 스크립트를 열었을 때 줄 번호가 다른 줄 옆에 남아 있던 것.

## 1.10.0

- 테마: 보기 → 테마에서 시스템 설정대로 · 밝게 · 어둡게. 창, 스크립트, 그림과 곡선의 색이 함께 바뀐다.
- 글꼴: 보기 → 글꼴에서 화면과 스크립트의 글꼴을 따로 고른다. 고르지 않으면 그 컴퓨터에 있는 것 가운데 정해 둔 차례로 쓴다(Pretendard, Inter, .. / JetBrains Mono, ..). 글자 사이를 화소에 맞추던 것을 껐다.
- 편집기의 Vim 키(편집 → Vim 키): 이동과 횟수, `d c y > < gc` 와 텍스트 객체, `v` `V`, `.`, `u`, `/ n N *`, `:w :q :e :make :%s` 와 줄 번호. 한글 자판에서도 명령으로 듣는다. 매크로, 레지스터 이름, 분할은 없다.
- `simulator.look` 과 스크립트의 말 `view("speed", colors="viridis", most=200, names=False)`: 그림에 무엇을 어떤 색으로 볼지. 결과 설정과 같은 것이라, 설정에서 고치면 스크립트에 적히고 스크립트에서 고치면 설정이 바뀐다. `view` 만 바뀌면 계산은 이어진다. 프로그램은 `colors()` 와 `most()` 를 설정에 넣고 `LOOKS` 에 적는다. `--picture` 도 이 색을 쓴다.
- 예약어를 몰라도 찾는다: 빈 줄에 `벽`, `바람`, `voltage` 처럼 적으면 그 일을 하는 말이 나온다(`Deck.ALSO`). 모델의 "스크립트에 쓰는 말" 에 모든 말이 설명과 함께 있고 누르면 들어간다.
- `Simulator.lacking`: 보려는 것에 스크립트의 어떤 말이 모자라면 넣을지, 그 말이 있는 예제를 열지 묻는다.
- `render_field(.., colors=)`: 아홉 색의 r g b.

## 1.9.1

- `simulator.model`: 가지에 붙은 결과 설정 가운데 지금 화면에 쓰이는 것(`relevant`)만 칸으로 나온다.
- 창: 한쪽이 빈 나눔이 있을 때 터미널에 GTK 오류가 찍히던 것을 고쳤다.

## 1.9.0

- `simulator.model`: 스크립트를 트리로 보여 주고, 고른 것의 인자를 칸으로 고친다. 프로그램은 `TREE = True` 와 `tree` · `fields` · `fresh` 로 가지와 칸을 말한다. 고친 결과는 스크립트의 글이고, 스크립트가 받아들일 수 없는 것은 적히지 않는다.
- 창(`gui/csrc/dock`): 판을 몇 번이든 나눈다. 제목을 끌어 다른 판의 가장자리에 놓으면 나란히, 가운데에 놓으면 겹친다. ▣ 는 창 안의 작은 창(끌어 옮기고 모서리로 늘인다), ↗ 는 따로 뜬 창, × 는 감추기. 한 번 더 누르면 있던 자리로 돌아간다. 배치는 `H0.25(a,V0.6(b,c+d))` 같은 글로 기억한다.
- `Window(outline=True)`: `tree`, `form`, `log`. 기록 판에 시각과 함께 줄이 쌓인다.
- `Motion(.., length=)`: 이동량을 말할 때의 길이 단위.
- **달라진 것**: 예전에 기억한 판의 배치는 쓰지 않는다. 스크립트 · 모델 · 설정 판은 감춘 채로 시작하지 않는다.

## 1.8.1

- 고침: Homebrew, conda, Nix 의 GTK 에서 저장이나 열기를 누르면 `No GSettings schemas are installed on the system` 과 함께 프로그램이 끝나던 것. 불려 온 GTK 옆에서 설정 설명(schema)을 찾고, 컴파일되어 있지 않으면 `~/.cache/m00nny` (macOS 는 그 시스템의 캐시 폴더)에 만들어 쓴다. 그래도 없으면 경로를 적는 칸이 나온다.
- 고침: 한글 자판에서 단축키와 action 의 키가 듣지 않던 것. 자판에 적힌 영문자로 읽는다. 떼어 낸 판의 창에서도 듣는다.
- macOS: Command 를 Ctrl 처럼 쓰고, 메뉴와 안내에 ⌘ 로 적는다. 자동완성은 ⌥Esc 로도 부른다(Ctrl+Space 는 입력 소스 바꾸기와 겹친다).

## 1.8.0

- `simulator.sweep`: 스크립트의 수 하나가 값을 바꿔 가며 계산되고(`h = sweep("높이", 2, 10, 9)`), 잰 값(`measure`)이 곡선 판에 그래프로 나온다. 두 번째 sweep 은 값마다 선 하나. 그래프를 누르면 그 값의 그림이 나온다. 프로그램은 `MEASURES`, `measures`, `probe` 로 잴 것을 내고 `graph` 설정에 `"sweep"` 을 둔다.
- 고침: 창의 글을 다른 스레드에서 읽을 때 글이 바뀌는 중이면 멈추던 것.

## 1.7.0

- 편집기(`gui/csrc/editor`): 줄 번호, 자동완성, 채울 자리가 있는 줄, 쓰는 중의 인자 설명, 틀린 줄, 찾기 · 바꾸기, 접기, 탭. 새 의존성은 없다.
- 창(`gui/csrc/desk`): 메뉴, 도구줄, 옮기고 떼어 내고 숨기는 판. `Window(desk=True)`. 배치와 열린 파일을 기억한다(`simulator.desk`, `M00NNY_STATE`).
- `simulator.modules`: 스크립트가 옆의 스크립트를 `import` 한다. `place("파일", at=)`. `simulator.parts`: `# %%` 조각을 끄고, 파일로 떼어 낸다.
- `simulator.action`: `action(이름, key="f", turn=-30, move=.., over=80, about=.., at=..)`. 키나 단추로 움직이고 다시 누르면 돌아온다. 시간에 따라 가는 프로그램이 `push` · `motion` 으로 받는다.
- `simulator.help`: 프로그램이 자기 말을 `HELP` 와 `tell` 로 설명한다.
- 고침: 1.6.0 에서 `Simulator.above` 가 빠져 있었다. 이것을 스스로 만들지 않은 프로그램(flowfield)은 그림을 누를 때마다 `AttributeError` 를 터미널에 쏟았고 그림에서 고치기가 되지 않았다.
- 고침: 프로그램의 잘못은 상태 줄에 남고, 같은 것은 터미널에 한 번만 나온다. Ctrl+C 는 조용히 끝난다.
- `algorithm.Brownian` (`[ml]`, C++): 본 자리를 기억하는 브라운 경로. 아무 순서로나 본다: 아는 자리 뒤는 걸음이고, 아는 두 자리 사이는 다리이며, 본 자리는 다시 봐도 같다. 경로마다 제 시각을 갖는 여러 경로를 한꺼번에, 여러 시각을 한꺼번에 뽑는다. 원소마다의 표준편차(`std`), 정해 둔 상태(`pin`), `torch.Generator`.

## 1.6.0

- `simulator.hand`, `simulator.edit`: 그림 위에서 편집한다. 고르기, 끌어 옮기기, 손잡이로 늘이기 · 꼭짓점 · 돌리기, 복제(Ctrl+D), 지우기, 화살표, 되돌리기(Ctrl+Z, Ctrl+Shift+Z). 끄는 동안 가까운 변에 붙고(Alt 로 끔), Shift 는 곧게 또는 15° 씩. 고친 결과는 스크립트의 수로 남는다. 반복문이나 함수에서 나온 것은 함께 움직인다.
- 3차원 장면은 위에서 본 x–z 에서도 고친다(`Simulator.above`).
- 스크립트의 줄과 그림이 서로 짚는다: 커서가 있는 줄의 것이 골라지고, 고른 것의 줄에 색이 든다.
- `simulator.deck`: 영역이 어느 줄에서 나왔는지(`Region.where`), 스크립트에서 쓰는 `shifted`.
- `gui.window`: 글쇠와 커서(`event`), 줄에 색(`mark`), 눌린 글쇠(`held`).

## 1.5.0

- `simulator.deck`: 반도체 시뮬레이터의 입력처럼 적는 장면. `size(x, y, z)`, `region(이름, 재료, x=(어디부터, 어디까지), y=.., round=..)`, `circle`, `polygon`, `cylinder`, `drawing`, `tilt`. 파이썬 그대로라 `for` 로 늘어놓을 수 있다. 그림 위에서 끈 것은 스크립트 한 줄이 된다.
- `simulator`: 그림 위의 이름표(`labels`), 장면의 줄이 아닌 끌기(`dragged`), 끈 것을 스크립트로(`code`), 프로그램의 단추(`pressed`), 알갱이의 자리 바꾸기(`specks`). `gui.window`: `labels`.
- `util.units`: 접두어 a, f.

## 1.4.0

- `simulator`: 창이 시뮬레이션 툴의 순서를 따른다. 프로그램이 `GROUPS` 로 단계를 정하면 왼쪽에 단계 목록(이름 아래에 지금 값)과 고른 단계의 설정이, 그림 위에 보기가 놓인다. 없으면 예전 배치다. 새로: `unit`, `axes`, `clicked`, `summary`, `View.unit`.
- `simulator`: 장면이 스크립트인 프로그램(`SCRIPT = ".py"`, `program.script()`), 연 파일을 따라가기, 저장, `read`(예전 글을 지금 말로).
- `gui`: 여러 줄 글에 색(주석 · 따옴표 · 수 · 예약어), 줄 맞춤 들여쓰기, 끌어서 옮기는 경계.
- `simulator.lines`: 등고선(`contours`), 점을 잇는 선(`along`), 둥근 간격(`steps`).
- `util.params`: `param` 에 `unit`, `group`. `util.units`: 접두어를 붙인 단위(`prefixed`, `said`).
- `gui`: 자와 범례의 단위, 포인터 자리의 값, 슬라이더 곁의 숫자 칸(로그 슬라이더도 직접 친다), `summary`, `step`, `axes`.

## 1.3.0

- `simulator`: `outlines`, 그림 위에 늘 남는 선(놓인 것의 둘레). 창에서도 `--picture` 에서도 그린다.
- `gui.picture.draw_lines`: 창 없이 그린 그림 위에 선을 긋는다.
- `simulator.vectors`: 점 그림(PNG, JPG ..)을 곡선으로 바꾼다. 가장자리의 회색으로 점보다 잘게 찾고, 모서리와 구멍을 지키고, SVG 로 남긴다(`python -m m00nny_utils.simulator.vectors 그림.png 곡선.svg`). 장면의 `picture` 가 이것을 거치므로 작은 그림도 계단이 지지 않는다.

## 1.2.0

- `simulator`: 장면을 계산해 보여 주는 프로그램의 공통 틀. 창의 배치, 장면 글(모양 · 그림 · SVG · STL · OBJ · 투사도), 예, 보기, 그리는 도구, 곡선, 명령줄. flowfield 와 wavefield 가 이것의 구현이다. `simulator.trial` 은 보이지 않는 화면에 창을 띄워 시험한다.
- `util.words`: 한국어와 영어(`say`), `M00NNY_LANG`.
- `device/extension.cmake`: 카드를 쓰지 않는 확장은 `m00nny_extension(이름 PLAIN)`, `csrc/lanes.cpp` 는 없어도 된다.

## 1.1.0

- `util.params`: `param` 에 `names`, `lines`, `button`, `log`, `glyph`, `tiles`, `more`.
- `gui.window`: 색의 뜻을 적은 막대(`legend`), 눈금자(`span`), 장 위의 선(`segments`), 그림 위의 마우스(`pointed`), 끌어다 놓거나 고른 파일(`filed`, `ask_file`), 단추(`pressed`), 여러 줄 글, 접힌 설정.
- `__version__`.
- readme 를 새로 썼다. 있던 Python C API 메모는 `docs/python-c-api.md` 로 갔다.

## 1.0.0

처음 태그. 그때까지의 전부.
