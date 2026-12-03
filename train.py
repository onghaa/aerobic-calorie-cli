from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


FEATURE_COLUMNS = [
    "Gender",
    "Age",
    "Height",
    "Weight",
    "Duration",
    "Heart_Rate",
    "Body_Temp",
]
NUMERIC_COLUMNS = [
    "Age",
    "Height",
    "Weight",
    "Duration",
    "Heart_Rate",
    "Body_Temp",
]


def main() -> None:
    # 데이터 파일은 현재 터미널 위치가 아닌 이 스크립트의 폴더를 기준으로 찾습니다.
    data_dir = Path(__file__).resolve().parent / "data"
    exercise_path = data_dir / "exercise.csv"
    calories_path = data_dir / "calories.csv"

    for path in (exercise_path, calories_path):
        if not path.is_file():
            print(f"파일을 찾을 수 없습니다. 다음 경로를 확인하세요: {path}")
            return

    # ID 형식을 통일하고 앞뒤 공백을 제거해 정확히 짝을 맞춥니다.
    exercise = pd.read_csv(exercise_path, dtype={"User_ID": "string"})
    calories = pd.read_csv(calories_path, dtype={"User_ID": "string"})
    for name, frame in (
        ("exercise.csv", exercise),
        ("calories.csv", calories),
    ):
        if "User_ID" not in frame.columns:
            raise ValueError(f"{name}에 필수 열 'User_ID'가 없습니다.")
        frame["User_ID"] = frame["User_ID"].str.strip().replace("", pd.NA)
        if frame["User_ID"].isna().any():
            raise ValueError(f"{name}에 비어 있는 User_ID가 있습니다.")
        if frame["User_ID"].duplicated().any():
            raise ValueError(f"{name}에 중복된 User_ID가 있습니다.")

    exercise_ids = set(exercise["User_ID"])
    calories_ids = set(calories["User_ID"])
    if exercise_ids != calories_ids:
        raise ValueError(
            "두 파일의 User_ID가 일치하지 않습니다 "
            f"(exercise.csv에만 있는 ID: {len(exercise_ids - calories_ids)}개, "
            f"calories.csv에만 있는 ID: {len(calories_ids - exercise_ids)}개)."
        )

    # 키가 양쪽에서 한 번씩만 나타나는지 확인하며 결합합니다.
    data = pd.merge(
        exercise,
        calories,
        on="User_ID",
        how="inner",
        validate="one_to_one",
    )
    print(f"전체 행 수: {len(data)}")

    # 예측에 지정된 열만 사용해 ID와 정답 값이 입력에 섞이지 않게 합니다.
    features = data[FEATURE_COLUMNS]
    target = data["Calories"]
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
    )
    print(f"학습용 행 수: {len(x_train)}")
    print(f"최종 테스트용 행 수: {len(x_test)}")

    # 성별은 원-핫 인코딩하고, 숫자 열은 변환 없이 그대로 전달합니다.
    preprocessor = ColumnTransformer(
        transformers=[
            ("gender", OneHotEncoder(handle_unknown="ignore"), ["Gender"]),
            ("numeric", "passthrough", NUMERIC_COLUMNS),
        ]
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )

    # 최종 테스트용 데이터는 사용하지 않고 학습용 데이터만 5겹 검증합니다.
    scores = cross_validate(
        pipeline,
        x_train,
        y_train,
        cv=5,
        scoring={
            "r2": "r2",
            "mae": "neg_mean_absolute_error",
        },
    )
    mean_r2 = scores["test_r2"].mean()
    mean_mae = -scores["test_mae"].mean()
    print(f"학습용 5겹 교차검증 평균 R²: {mean_r2:.4f}")
    print(f"학습용 5겹 교차검증 평균 MAE: {mean_mae:.4f} kcal")


if __name__ == "__main__":
    main()