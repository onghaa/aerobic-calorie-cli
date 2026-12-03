from pathlib import Path

import pandas as pd


def main() -> None:
    # 현재 작업 폴더와 관계없이 스크립트 위치를 기준으로 데이터 경로를 찾습니다.
    data_dir = Path(__file__).resolve().parent / "data"
    exercise_path = data_dir / "exercise.csv"
    calories_path = data_dir / "calories.csv"
    paths = {
        "exercise.csv": exercise_path,
        "calories.csv": calories_path,
    }

    # 파일이 없으면 확인할 전체 경로를 알려 주고 종료합니다.
    missing_paths = [path for path in paths.values() if not path.is_file()]
    if missing_paths:
        for path in missing_paths:
            print(f"파일을 찾을 수 없습니다. 다음 경로를 확인하세요: {path}")
        return

    # ID를 문자열로 읽어 두 파일의 ID 형식을 일관되게 비교합니다.
    exercise = pd.read_csv(exercise_path, dtype={"User_ID": "string"})
    calories = pd.read_csv(calories_path, dtype={"User_ID": "string"})
    frames = {
        "exercise.csv": exercise,
        "calories.csv": calories,
    }

    for name, frame in frames.items():
        if "User_ID" not in frame.columns:
            raise ValueError(f"{name}에 필수 열 'User_ID'가 없습니다.")

        # 공백만 있는 ID도 빈 값으로 처리합니다. 원본 CSV는 변경하지 않습니다.
        frame["User_ID"] = frame["User_ID"].str.strip().replace("", pd.NA)

        print(f"\n[{name}]")
        print(f"행 수: {len(frame)}")
        print(f"열 이름: {list(frame.columns)}")
        print("열별 결측치 수:")
        print(frame.isna().sum().to_string())

        valid_ids = frame["User_ID"].dropna()
        print(f"User_ID 중복 수: {valid_ids.duplicated().sum()}")

    exercise_ids = set(exercise["User_ID"].dropna())
    calories_ids = set(calories["User_ID"].dropna())
    exercise_only = exercise_ids - calories_ids
    calories_only = calories_ids - exercise_ids

    print("\n[ID 비교]")
    print(f"exercise.csv에만 있는 ID 수: {len(exercise_only)}")
    print(f"calories.csv에만 있는 ID 수: {len(calories_only)}")

    has_empty_ids = (
        exercise["User_ID"].isna().any() or calories["User_ID"].isna().any()
    )
    has_duplicates = (
        exercise["User_ID"].dropna().duplicated().any()
        or calories["User_ID"].dropna().duplicated().any()
    )
    has_unmatched_ids = bool(exercise_only or calories_only)

    # 키가 비었거나 중복되거나 짝이 맞지 않으면 결합하지 않습니다.
    if has_empty_ids or has_duplicates or has_unmatched_ids:
        print("\n데이터 검증에 실패해 결합하지 않습니다.")
        if has_empty_ids:
            print("이유: 하나 이상의 파일에 비어 있는 User_ID가 있습니다.")
        if has_duplicates:
            print("이유: 하나 이상의 파일에 중복된 User_ID가 있습니다.")
        if has_unmatched_ids:
            print("이유: 두 파일에 서로 짝이 맞지 않는 User_ID가 있습니다.")
        return

    # 모든 ID가 각각 한 번씩 존재할 때만 일대일 결합합니다.
    merged = pd.merge(
        exercise,
        calories,
        on="User_ID",
        how="inner",
        validate="one_to_one",
    )
    print(f"\n결합 후 행 수: {len(merged)}")


if __name__ == "__main__":
    main()