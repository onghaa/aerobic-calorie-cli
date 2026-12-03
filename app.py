import math
from pathlib import Path

import joblib
import pandas as pd


UNITS = {
    "Age": "세",
    "Height": "cm",
    "Weight": "kg",
    "Duration": "분",
    "Heart_Rate": "bpm",
    "Body_Temp": "°C",
}


def choose_gender(gender_values: list[str]) -> str:
    # 저장된 성별 범주로 번호 선택지를 만듭니다.
    while True:
        print("Gender 선택:")
        for number, gender in enumerate(gender_values, start=1):
            print(f"{number}. {gender}")

        choice = input("번호를 입력하세요: ")
        try:
            selected_number = int(choice)
        except ValueError:
            print("목록에 있는 번호를 입력하세요.")
            continue

        if 1 <= selected_number <= len(gender_values):
            return gender_values[selected_number - 1]
        print("목록에 있는 번호를 입력하세요.")


def read_numeric_value(
    feature_name: str,
    numeric_range: dict[str, float],
) -> float:
    minimum = numeric_range["min"]
    maximum = numeric_range["max"]
    unit = UNITS[feature_name]

    # 올바른 값이 입력될 때까지 이 항목만 다시 묻습니다.
    while True:
        raw_value = input(
            f"{feature_name} ({unit}, {minimum:g}~{maximum:g}): "
        )
        try:
            value = float(raw_value)
        except ValueError:
            print("숫자로 입력해 주세요.")
            continue

        if not math.isfinite(value):
            print("유한한 숫자로 입력해 주세요.")
            continue
        if not minimum <= value <= maximum:
            print(f"{minimum:g}~{maximum:g} 범위 안의 숫자를 입력해 주세요.")
            continue
        return value


def main() -> None:
    # 모델 파일은 현재 터미널 위치가 아닌 앱 파일 위치를 기준으로 찾습니다.
    model_path = (
        Path(__file__).resolve().parent
        / "models"
        / "calorie_model.joblib"
    )
    if not model_path.is_file():
        print(f"모델 파일을 찾을 수 없습니다: {model_path}")
        print("먼저 train.py를 실행해 모델을 생성하세요.")
        return

    saved_data = joblib.load(model_path)
    model = saved_data["model"]
    feature_columns = saved_data["feature_columns"]
    numeric_ranges = saved_data["numeric_ranges"]
    gender_values = saved_data["gender_values"]

    while True:
        print("\n1. 소모 칼로리 예측")
        print("0. 종료")
        menu_choice = input("메뉴를 선택하세요: ").strip()

        if menu_choice == "0":
            print("프로그램을 종료합니다.")
            return
        if menu_choice != "1":
            print("1 또는 0을 입력해 주세요.")
            continue

        # 저장된 입력 열 순서대로 값을 모아 한 행의 데이터프레임을 만듭니다.
        values: dict[str, str | float] = {}
        for feature_name in feature_columns:
            if feature_name == "Gender":
                values[feature_name] = choose_gender(gender_values)
            else:
                values[feature_name] = read_numeric_value(
                    feature_name,
                    numeric_ranges[feature_name],
                )

        input_data = pd.DataFrame(
            [[values[name] for name in feature_columns]],
            columns=feature_columns,
        )
        prediction = model.predict(input_data)[0]
        print(f"예상 소모 칼로리: {prediction:.2f} kcal")


if __name__ == "__main__":
    main()