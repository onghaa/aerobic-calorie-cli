# aerobic-calorie-cli

## 데이터 준비

이 프로젝트는 운동 기록을 바탕으로 예상 소모 칼로리(kcal)를 계산합니다.

1. [Kaggle 운동 칼로리 데이터셋](https://www.kaggle.com/datasets/fmendes/fmendesdat263xdemos)에서 데이터를 다운로드합니다.
2. 압축을 푼 뒤, `README.md`와 같은 위치에 `data` 폴더를 만듭니다.
3. `exercise.csv`와 `calories.csv`를 `data` 폴더에 넣습니다.

원본 CSV는 이 GitHub 저장소에 포함하지 않습니다.

## 설치 및 실행 방법 (Windows PowerShell)

Python이 설치된 환경에서 이 저장소를 내려받고, `README.md`가 있는 프로젝트
폴더를 VS Code로 엽니다. 위의 '데이터 준비'를 따라 두 CSV를 `data` 폴더에
넣은 뒤, VS Code에서 **터미널 → 새 터미널**을 엽니다.

아래 명령을 위에서부터 한 줄씩 실행합니다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe inspect_data.py
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe app.py
```

- `python`이 인식되지 않지만 `py`가 작동한다면 첫 줄을 `py -m venv .venv`로 실행합니다.
- `inspect_data.py`는 두 CSV를 읽고 `User_ID`로 결합할 수 있는지 검사합니다.
- `train.py`는 모델을 학습·평가하고 `models/calorie_model.joblib`을 생성합니다.
  모델 파일은 저장소에 포함하지 않으므로 처음 실행할 때는 학습이 필요합니다.
- `app.py`는 저장된 모델을 불러옵니다. 모델이 이미 만들어져 있다면
  다음 실행부터는 마지막 줄만 실행하면 됩니다.

## 프로그램 기능

1. **소모 칼로리 예측:** 신체 정보와 운동 기록을 입력하면 예상 소모량(kcal)을 표시합니다.
2. **두 운동 시간 비교:** 다른 조건을 고정하고 운동 시간만 바꿔 두 예상 소모량과 차이를 표시합니다.
3. **목표 칼로리 도달 시간 탐색:** 학습 데이터의 시간 범위에서 목표 소모량 이상으로 예측되는 첫 정수 분을 찾습니다.
0번을 선택하면 프로그램을 종료합니다.

이 모델은 운동 종류별로 소모량을 구분하지 않습니다. 2번과 3번은 심박수와
체온을 고정한 조건에서의 추정이며, 실제 운동 처방이 아닙니다.