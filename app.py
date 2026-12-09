"""유산소 운동 소모 칼로리 예측 CLI.

train.py가 저장한 모델(models/calorie_model.joblib)을 불러와 사용한다.
신체 정보는 처음 한 번만 입력받고 모든 기능에서 다시 사용한다.

  1. 소모 칼로리 예측
  2. 두 운동 비교(시간·강도)
  3. 목표 칼로리 운동 시간 찾기
"""

import math

import joblib
import pandas as pd

from calorie_data import MODEL_PATH


GENDER_NAMES = {"female": "여성", "male": "남성"}
NOTICE = "※ 운동 종류를 구분하지 않는 데이터로 만든 추정치이며, 의학적 처방이 아닙니다."


def read_number(label: str, minimum: float, maximum: float, integer: bool = False):
    """범위 안의 숫자가 입력될 때까지 같은 항목만 다시 묻는다."""
    while True:
        raw_value = input(f"{label} ({minimum:g}~{maximum:g}): ").strip()
        try:
            value = float(raw_value)
        except ValueError:
            print("  숫자로 입력해 주세요.")
            continue
        if not math.isfinite(value):
            print("  유한한 숫자로 입력해 주세요.")
            continue
        if integer and not value.is_integer():
            print("  정수로 입력해 주세요.")
            continue
        if not minimum <= value <= maximum:
            print(f"  {minimum:g}~{maximum:g} 범위 안에서 입력해 주세요.")
            continue
        return int(value) if integer else value


def choose_gender(gender_values: list[str]) -> str:
    options = "  ".join(
        f"{number}. {GENDER_NAMES.get(gender, gender)}"
        for number, gender in enumerate(gender_values, start=1)
    )
    while True:
        choice = input(f"성별 ({options}): ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(gender_values):
            return gender_values[int(choice) - 1]
        print("  목록에 있는 번호를 입력해 주세요.")


def read_profile(bundle: dict) -> dict:
    """성별·나이·키·체중을 입력받는다. 키와 체중은 학습 데이터에 있던 조합만 허용한다."""
    print("\n[신체 정보 입력]")
    gender = choose_gender(bundle["gender_values"])
    age_range = bundle["numeric_ranges"]["Age"]
    age = read_number("나이(세)", age_range["min"], age_range["max"])

    # 키·체중 범위와 BMI 범위는 성별마다 학습 데이터에서 계산해 둔 값이다.
    limits = bundle["input_limits"]["by_gender"][gender]
    while True:
        height = read_number("키(cm)", *limits["Height"])
        weight = read_number("체중(kg)", *limits["Weight"])
        bmi = weight / (height / 100) ** 2
        low, high = limits["BMI"]
        if low <= bmi <= high:
            break
        print(
            f"  키 {height:g}cm, 체중 {weight:g}kg의 BMI는 {bmi:.1f}로, "
            f"학습 데이터의 {GENDER_NAMES[gender]} BMI 범위({low:.1f}~{high:.1f}) 밖입니다."
        )
        print("  이 조합에서는 예측을 신뢰할 수 없어 키와 체중을 다시 입력받습니다.")
    return {"Gender": gender, "Age": age, "Height": height, "Weight": weight}


def describe_profile(profile: dict) -> str:
    return (
        f"{GENDER_NAMES[profile['Gender']]}, {profile['Age']:g}세, "
        f"{profile['Height']:g}cm, {profile['Weight']:g}kg"
    )


def heart_rate_range(bundle: dict, minutes: int) -> tuple[float, float]:
    # 학습 데이터에서 이 운동 시간(앞뒤 1분 포함)에 관측된 심박수 범위
    low, high = bundle["input_limits"]["heart_rate_by_minute"][minutes]
    return low, high


def read_workout(bundle: dict) -> dict:
    """운동 시간(정수 분)과 그 시간에 맞는 범위의 평균 심박수를 입력받는다."""
    duration_range = bundle["numeric_ranges"]["Duration"]
    minutes = read_number(
        "운동 시간(분, 정수)", duration_range["min"], duration_range["max"], integer=True
    )
    low, high = heart_rate_range(bundle, minutes)
    heart_rate = read_number(f"운동 중 평균 심박수(bpm, {minutes}분 운동 기준)", low, high)
    return {"Duration": minutes, "Heart_Rate": heart_rate}


def predict_calories(bundle: dict, profile: dict, workout: dict) -> float:
    # 모델에 저장된 열 순서대로 한 행을 만들어 예측한다.
    row = pd.DataFrame([{**profile, **workout}])[bundle["feature_columns"]]
    prediction = float(bundle["model"].predict(row)[0])
    # 허용 범위 안에서도 매우 짧고 가벼운 운동은 0보다 조금 작게 예측될 수 있어 0으로 처리한다.
    return max(prediction, 0.0)


def feature_predict(bundle: dict, profile: dict) -> None:
    """기능 1: 한 번의 운동 기록으로 예상 소모 칼로리를 계산한다."""
    print("\n[1. 소모 칼로리 예측]")
    workout = read_workout(bundle)
    calories = predict_calories(bundle, profile, workout)
    print(
        f"\n결과: {workout['Duration']}분, 평균 심박수 {workout['Heart_Rate']:g}bpm 운동의 "
        f"예상 소모 칼로리는 {calories:.1f} kcal입니다."
    )
    print(f"      분당 평균 {calories / workout['Duration']:.2f} kcal를 소모합니다.")
    print(NOTICE)


def feature_compare(bundle: dict, profile: dict) -> None:
    """기능 2: 시간과 강도(심박수)가 다른 두 운동의 예상 소모량을 비교한다.

    예) '천천히 30분 걷기(심박수 95)'와 '빠르게 20분 달리기(심박수 120)' 중 어느 쪽이
    더 많이 소모하는지, 분당 효율은 몇 배인지 비교한다.
    """
    print("\n[2. 두 운동 비교]")
    results = []
    for name in ("A", "B"):
        print(f"- 운동 {name}")
        workout = read_workout(bundle)
        calories = predict_calories(bundle, profile, workout)
        results.append((name, workout, calories))

    print("\n결과")
    for name, workout, calories in results:
        print(
            f"  운동 {name}: {workout['Duration']}분, 평균 심박수 {workout['Heart_Rate']:g}bpm"
            f" -> {calories:.1f} kcal (분당 {calories / workout['Duration']:.2f} kcal)"
        )

    (_, workout_a, calories_a), (_, workout_b, calories_b) = results
    difference = calories_b - calories_a
    if abs(difference) < 0.05:
        print("  두 운동의 예상 소모량이 같습니다.")
    else:
        more, less = ("B", "A") if difference > 0 else ("A", "B")
        print(f"  운동 {more}가 운동 {less}보다 {abs(difference):.1f} kcal 더 소모합니다.")

    rate_a = calories_a / workout_a["Duration"]
    rate_b = calories_b / workout_b["Duration"]
    if rate_a > 0 and rate_b > 0:
        faster, slower = ("B", "A") if rate_b >= rate_a else ("A", "B")
        ratio = max(rate_a, rate_b) / min(rate_a, rate_b)
        print(f"  분당 소모량은 운동 {faster}가 운동 {slower}의 {ratio:.2f}배입니다.")
    print(NOTICE)


def read_target_calories() -> float:
    while True:
        raw_value = input("목표 소모 칼로리(kcal): ").strip()
        try:
            target = float(raw_value)
        except ValueError:
            print("  숫자로 입력해 주세요.")
            continue
        if not math.isfinite(target) or target <= 0:
            print("  0보다 큰 숫자로 입력해 주세요.")
            continue
        return target


def feature_target(bundle: dict, profile: dict) -> None:
    """기능 3: 목표 소모 칼로리에 도달하려면 몇 분 운동해야 하는지 찾는다.

    입력한 평균 심박수가 학습 데이터에서 관측된 운동 시간 안에서만 1분 단위로
    탐색한다. 한 번의 운동으로 도달할 수 없으면 몇 회로 나누어야 하는지 안내한다.
    """
    print("\n[3. 목표 칼로리 운동 시간 찾기]")
    target = read_target_calories()
    heart_rate_limits = bundle["numeric_ranges"]["Heart_Rate"]
    heart_rate = read_number(
        "운동 중 평균 심박수(bpm)", heart_rate_limits["min"], heart_rate_limits["max"]
    )

    # 이 심박수가 학습 데이터에 있던 운동 시간(분)만 후보로 쓴다.
    candidates = []
    for minutes in sorted(bundle["input_limits"]["heart_rate_by_minute"]):
        low, high = heart_rate_range(bundle, minutes)
        if low <= heart_rate <= high:
            candidates.append(minutes)
    if not candidates:
        print("  이 심박수는 학습 데이터에서 관측된 운동 시간이 없어 계산할 수 없습니다.")
        return
    first, last = candidates[0], candidates[-1]
    predictions = {
        minutes: predict_calories(
            bundle, profile, {"Duration": minutes, "Heart_Rate": heart_rate}
        )
        for minutes in candidates
    }

    print("\n결과")
    print(
        f"  평균 심박수 {heart_rate:g}bpm은 학습 데이터에서 {first}~{last}분 운동에서 "
        "관측되어, 이 범위에서 1분 단위로 계산했습니다."
    )
    reached = next((m for m in candidates if predictions[m] >= target), None)
    if reached is not None and reached == first and first > 1:
        # 더 짧은 시간에도 도달할 수 있지만, 그 시간대는 학습 데이터에 없어 계산하지 않는다.
        print(
            f"  목표 {target:g} kcal: 가장 짧은 {first}분 운동에서도 이미 약 "
            f"{predictions[first]:.1f} kcal로 목표를 넘습니다."
        )
        print(
            f"  이 심박수로 {first}분보다 짧게 운동한 기록은 학습 데이터에 없어 더 짧은 "
            "시간은 계산하지 않았습니다. 짧게 운동할 계획이라면 더 낮은 심박수로 다시 계산해 보세요."
        )
    elif reached is not None:
        print(
            f"  목표 {target:g} kcal: 약 {reached}분 운동하면 도달합니다 "
            f"(예상 {predictions[reached]:.1f} kcal)."
        )
    else:
        longest = predictions[last]
        print(
            f"  목표 {target:g} kcal: 한 번의 운동으로는 최대 {last}분, "
            f"약 {longest:.1f} kcal까지만 예측할 수 있어 도달하지 못합니다."
        )
        if longest > 0:
            sessions = math.ceil(target / longest)
            print(
                f"  {last}분 운동을 {sessions}회로 나누어 하면 목표에 도달합니다 "
                f"(예상 합계 {longest * sessions:.1f} kcal)."
            )
    print(NOTICE)


FEATURES = {
    "1": ("소모 칼로리 예측", feature_predict),
    "2": ("두 운동 비교(시간·강도)", feature_compare),
    "3": ("목표 칼로리 운동 시간 찾기", feature_target),
}


def load_bundle() -> dict | None:
    # 모델 파일은 현재 터미널 위치가 아닌 프로젝트 폴더를 기준으로 찾는다.
    if not MODEL_PATH.is_file():
        print(f"모델 파일을 찾을 수 없습니다: {MODEL_PATH}")
        print("먼저 train.py를 실행해 모델을 생성하세요.")
        return None
    return joblib.load(MODEL_PATH)


def main() -> None:
    bundle = load_bundle()
    if bundle is None:
        return
    metrics = bundle["metrics"]
    print("=== 유산소 운동 소모 칼로리 예측 프로그램 ===")
    print(
        f"모델: {bundle['model_name']}({metrics['best_params']}), "
        f"테스트 R² {metrics['test_r2']:.5f}, 평균 절대 오차 {metrics['test_mae']:.2f} kcal"
    )

    profile = None
    while True:
        print()
        for key, (title, _) in FEATURES.items():
            print(f"{key}. {title}")
        print("4. 신체 정보 다시 입력")
        print("0. 종료")
        choice = input("메뉴를 선택하세요: ").strip()

        if choice == "0":
            print("프로그램을 종료합니다.")
            return
        if choice == "4":
            profile = read_profile(bundle)
            print(f"신체 정보를 저장했습니다: {describe_profile(profile)}")
            continue
        if choice not in FEATURES:
            print("메뉴에 있는 번호를 입력해 주세요.")
            continue

        if profile is None:
            profile = read_profile(bundle)
        else:
            print(f"\n(신체 정보: {describe_profile(profile)} / 바꾸려면 메뉴 4)")
        FEATURES[choice][1](bundle, profile)


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\n입력이 취소되어 프로그램을 종료합니다.")
