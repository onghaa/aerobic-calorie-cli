import math
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline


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
    prompt_label: str | None = None,
) -> float:
    minimum = numeric_range["min"]
    maximum = numeric_range["max"]
    unit = UNITS[feature_name]
    label = prompt_label or f"{feature_name} ({unit})"

    # 올바른 값이 입력될 때까지 이 항목만 다시 묻습니다.
    while True:
        raw_value = input(f"{label} ({minimum:g}~{maximum:g}): ")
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


def read_target_calories() -> float:
    # 목표값은 양수이면서 유한한 숫자일 때만 받습니다.
    while True:
        raw_value = input("목표 소모 칼로리(kcal)를 입력하세요: ")
        try:
            target = float(raw_value)
        except ValueError:
            print("목표값은 숫자로 입력해 주세요.")
            continue

        if not math.isfinite(target) or target <= 0:
            print("목표값은 0보다 큰 유한한 숫자여야 합니다.")
            continue
        return target


def predict_calories(
    model: Pipeline,
    feature_columns: list[str],
    values: dict[str, str | float],
) -> float:
    # 모델에 저장된 열 순서대로 한 행을 만들어 예측합니다.
    input_data = pd.DataFrame(
        [[values[name] for name in feature_columns]],
        columns=feature_columns,
    )
    return float(model.predict(input_data)[0])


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
        print("2. 두 운동 시간 비교")
        print("3. 목표 칼로리에 도달하는 예상 시간 찾기")
        print("0. 종료")
        menu_choice = input("메뉴를 선택하세요: ").strip()

        if menu_choice == "0":
            print("프로그램을 종료합니다.")
            return
        if menu_choice not in ("1", "2", "3"):
            print("1, 2, 3 또는 0을 입력해 주세요.")
            continue

        # 시간 비교와 목표 시간 찾기에서는 공통 입력만 먼저 받습니다.
        values: dict[str, str | float] = {}
        for feature_name in feature_columns:
            if feature_name == "Gender":
                values[feature_name] = choose_gender(gender_values)
            elif feature_name == "Duration" and menu_choice in ("2", "3"):
                continue
            else:
                values[feature_name] = read_numeric_value(
                    feature_name,
                    numeric_ranges[feature_name],
                )

        if menu_choice == "1":
            prediction = predict_calories(model, feature_columns, values)
            print(f"예상 소모 칼로리: {prediction:.2f} kcal")
            continue

        if menu_choice == "3":
            target = read_target_calories()
            duration_range = numeric_ranges["Duration"]
            first_minute = math.ceil(duration_range["min"])
            last_minute = math.floor(duration_range["max"])
            match: tuple[int, float] | None = None

            # 저장된 시간 범위에서 짧은 정수 분부터 차례로 목표를 확인합니다.
            for duration in range(first_minute, last_minute + 1):
                candidate_values = {**values, "Duration": duration}
                estimated_calories = predict_calories(
                    model,
                    feature_columns,
                    candidate_values,
                )
                if estimated_calories >= target:
                    match = (duration, estimated_calories)
                    break

            if match is None:
                print("학습 시간 범위 내에서 목표에 도달하는 조건을 찾지 못했습니다")
            else:
                matched_duration, matched_calories = match
                print(f"목표 칼로리: {target:.2f} kcal")
                print(f"예상 운동 시간: {matched_duration}분")
                print(f"예상 소모량: {matched_calories:.2f} kcal")
            print("심박수와 체온을 같게 가정한 추정치이며, 운동 처방이 아닙니다")
            continue

        # 저장된 범위로 두 운동 시간을 각각 검증합니다.
        first_duration = read_numeric_value(
            "Duration",
            numeric_ranges["Duration"],
            "첫 번째 운동 시간(분)",
        )
        second_duration = read_numeric_value(
            "Duration",
            numeric_ranges["Duration"],
            "두 번째 운동 시간(분)",
        )
        first_values = {**values, "Duration": first_duration}
        second_values = {**values, "Duration": second_duration}
        first_prediction = predict_calories(
            model,
            feature_columns,
            first_values,
        )
        second_prediction = predict_calories(
            model,
            feature_columns,
            second_values,
        )

        print(f"첫 번째 운동 시간: {first_duration:.2f}분")
        print(f"첫 번째 예상 소모 칼로리: {first_prediction:.2f} kcal")
        print(f"두 번째 운동 시간: {second_duration:.2f}분")
        print(f"두 번째 예상 소모 칼로리: {second_prediction:.2f} kcal")

        difference = second_prediction - first_prediction
        difference_text = f"{abs(difference):.2f}"
        if difference_text == "0.00":
            print("예상 소모량 차이: 0.00 kcal")
        elif difference > 0:
            print(
                "두 번째 예상 소모량이 첫 번째보다 "
                f"{difference_text} kcal 많습니다."
            )
        else:
            print(
                "두 번째 예상 소모량이 첫 번째보다 "
                f"{difference_text} kcal 적습니다."
            )
        print("심박수와 체온이 같다고 가정한 비교 결과입니다")


if __name__ == "__main__":
    main()