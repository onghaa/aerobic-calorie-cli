"""운동 기록 데이터를 읽고 검증한 뒤 하나의 표로 결합하는 공용 모듈.

eda.py와 train.py가 같은 방식으로 데이터를 준비하도록 이 파일을 함께 사용한다.
inspect_data.py는 결합 전에 두 파일의 상태를 자세히 출력하는 점검용 스크립트다.
"""

from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
EXERCISE_PATH = DATA_DIR / "exercise.csv"
CALORIES_PATH = DATA_DIR / "calories.csv"
MODEL_PATH = PROJECT_DIR / "models" / "calorie_model.joblib"
FIGURE_DIR = PROJECT_DIR / "figures"
RESULT_DIR = PROJECT_DIR / "results"

TARGET_COLUMN = "Calories"
# 원본 데이터에 있는 입력 후보 열 전체
CANDIDATE_FEATURES = [
    "Gender",
    "Age",
    "Height",
    "Weight",
    "Duration",
    "Heart_Rate",
    "Body_Temp",
]
# 최종 모델 입력 열. Body_Temp를 뺀 근거는 train.py의 특성 선택 실험 결과
# (results/feature_selection.csv)와 eda.py의 체온-운동 시간 분석 참고.
FEATURE_COLUMNS = [
    "Gender",
    "Age",
    "Height",
    "Weight",
    "Duration",
    "Heart_Rate",
]
NUMERIC_FEATURES = [column for column in FEATURE_COLUMNS if column != "Gender"]


def _read_with_clean_ids(path: Path) -> pd.DataFrame:
    # ID를 문자열로 읽고 앞뒤 공백을 지워 두 파일의 ID를 정확히 비교한다.
    frame = pd.read_csv(path, dtype={"User_ID": "string"})
    if "User_ID" not in frame.columns:
        raise ValueError(f"{path.name}에 필수 열 'User_ID'가 없습니다.")
    frame["User_ID"] = frame["User_ID"].str.strip().replace("", pd.NA)
    if frame["User_ID"].isna().any():
        raise ValueError(f"{path.name}에 비어 있는 User_ID가 있습니다.")
    if frame["User_ID"].duplicated().any():
        raise ValueError(f"{path.name}에 중복된 User_ID가 있습니다.")
    return frame


def load_dataset() -> pd.DataFrame:
    """두 CSV를 검증하고 User_ID 기준으로 일대일 결합한 데이터를 돌려준다."""
    missing = [path for path in (EXERCISE_PATH, CALORIES_PATH) if not path.is_file()]
    if missing:
        paths = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(
            "데이터 파일을 찾을 수 없습니다. README의 '데이터 준비'를 참고하세요.\n"
            + paths
        )

    exercise = _read_with_clean_ids(EXERCISE_PATH)
    calories = _read_with_clean_ids(CALORIES_PATH)

    exercise_ids = set(exercise["User_ID"])
    calories_ids = set(calories["User_ID"])
    if exercise_ids != calories_ids:
        raise ValueError(
            "두 파일의 User_ID가 일치하지 않습니다 "
            f"(exercise.csv에만 있는 ID: {len(exercise_ids - calories_ids)}개, "
            f"calories.csv에만 있는 ID: {len(calories_ids - exercise_ids)}개)."
        )

    # 키가 양쪽에서 한 번씩만 나타나는지 확인하며 결합한다.
    return pd.merge(
        exercise,
        calories,
        on="User_ID",
        how="inner",
        validate="one_to_one",
    )
