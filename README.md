# aerobic-calorie-cli

신체 정보(성별, 나이, 키, 체중)와 운동 기록(운동 시간, 평균 심박수)으로 유산소 운동의
예상 소모 칼로리(kcal)를 예측하는 터미널(CLI) 프로그램입니다.
데이터과학과인공지능 과제 「데이터 기반 예측 모델 및 서비스 개발하기」 결과물입니다.

## 프로그램 기능

신체 정보는 처음 한 번만 입력하면 모든 기능에서 다시 사용합니다(메뉴 4에서 변경).

1. **소모 칼로리 예측**: 운동 시간과 평균 심박수를 입력하면 예상 소모 칼로리와 분당 소모량을 표시합니다.
2. **두 운동 비교**: 시간과 심박수가 다른 두 운동(예: 천천히 30분, 빠르게 20분)의
   예상 소모량, 차이, 분당 소모량 배율을 비교합니다.
3. **목표 칼로리 운동 시간 찾기**: 목표 소모량과 평균 심박수를 입력하면 필요한 운동 시간(분)을 찾고,
   한 번에 도달할 수 없으면 몇 회로 나누면 되는지 안내합니다.

입력값은 학습 데이터에 있던 범위와 조합(성별별 키, 체중, BMI와 운동 시간별 심박수)만 받습니다.
데이터에 없는 조합에서는 모델의 예측을 믿을 수 없기 때문입니다.

## 모델 요약

| 항목 | 내용 |
|---|---|
| 데이터 | Kaggle 운동 칼로리 데이터 15,000행 (학습 12,000 / 최종 테스트 3,000) |
| 입력 | Gender, Age, Height, Weight, Duration, Heart_Rate (Body_Temp는 실험 후 제외) |
| 비교한 알고리즘 | 선형, 릿지, K-최근접 이웃, 결정 트리, 랜덤 포레스트, 그래디언트 부스팅, 히스토그램 그래디언트 부스팅, 다항 회귀 |
| 최종 모델 | 다항 회귀(3차 PolynomialFeatures + LinearRegression) |
| 최종 테스트 | R² 0.99998, MAE 0.25 kcal, RMSE 0.29 kcal, 실제값 ±10% 이내 99.5% |

과제 기준 "정확도 80% 이상"은 회귀 문제이므로 결정계수 R² ≥ 0.80으로 판단했습니다.
자세한 수치는 `results/` 폴더, 그래프는 `figures/` 폴더에 있습니다.

## 파일 구성

| 파일 | 역할 |
|---|---|
| `app.py` | 저장된 모델을 불러와 세 가지 기능을 제공하는 CLI (응용 SW) |
| `train.py` | 특성 선택 실험, 알고리즘 비교와 튜닝, 최종 평가, 모델 저장 (모델 생성 코드) |
| `eda.py` | 탐색적 데이터 분석과 그래프 생성 |
| `inspect_data.py` | 두 CSV의 결측치, 중복, ID 일치 여부 점검 |
| `calorie_data.py` | 데이터 읽기, 검증, 결합 공용 함수와 경로 설정 |
| `plot_style.py` | 그래프 스타일과 OS별 한글 글꼴 설정 |
| `models/calorie_model.joblib` | 학습된 모델과 입력 허용 범위 (joblib, 약 6KB) |

## 설치 및 실행

Python 3.10 이상이 필요합니다(3.13에서 확인). 프로젝트 폴더를 VS Code로 열고
**터미널 → 새 터미널**에서 아래 명령을 차례로 실행합니다.

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

**macOS / Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

학습된 모델이 저장소에 포함되어 있어 데이터 없이도 `app.py`를 바로 실행할 수 있습니다.
Windows에서 `python`이 인식되지 않으면 첫 줄을 `py -m venv .venv`로 실행합니다.

## 모델을 직접 다시 만들기

1. [Kaggle 운동 칼로리 데이터셋](https://www.kaggle.com/datasets/fmendes/fmendesdat263xdemos)에서
   데이터를 내려받습니다(원본 CSV는 저장소에 포함하지 않습니다).
2. 압축을 풀고 `exercise.csv`, `calories.csv`를 프로젝트의 `data` 폴더에 넣습니다.
3. 아래 순서로 실행합니다(Windows는 `.venv/bin/python` 대신 `.\.venv\Scripts\python.exe`).

```bash
.venv/bin/python inspect_data.py   # 데이터 점검
.venv/bin/python eda.py            # 탐색적 분석, figures/ 그래프 생성
.venv/bin/python train.py          # 실험, 비교, 평가 후 models/, results/ 갱신 (약 1~2분)
```

## 한계

- 데이터에 운동 종류(걷기, 달리기, 자전거 등) 정보가 없어 종류별 차이를 반영하지 못합니다.
- 테스트 오차가 정답(정수 kcal)의 반올림 오차 수준으로 작아, 데이터가 일정한 공식으로
  만들어졌을 가능성이 큽니다. 실제 사람의 측정값에서는 오차가 더 클 수 있습니다.
- 결과는 추정치이며 의학적 운동 처방이 아닙니다.
