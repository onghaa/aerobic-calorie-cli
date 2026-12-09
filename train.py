import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from calorie_data import (
    CANDIDATE_FEATURES,
    FEATURE_COLUMNS,
    MODEL_PATH,
    NUMERIC_FEATURES,
    RESULT_DIR,
    TARGET_COLUMN,
    load_dataset,
)


def make_preprocessor(numeric_columns: list[str]) -> ColumnTransformer:
    # 성별은 원-핫 인코딩하고, 숫자 열은 변환 없이 그대로 전달합니다.
    return ColumnTransformer(
        transformers=[
            ("gender", OneHotEncoder(handle_unknown="ignore"), ["Gender"]),
            ("numeric", "passthrough", numeric_columns),
        ]
    )


def compare_body_temp(x_train: pd.DataFrame, y_train: pd.Series, cv: KFold) -> None:
    """Body_Temp를 입력에 넣을 때와 뺄 때의 교차검증 성능을 비교합니다.

    체온은 운동 시간과 상관이 0.90으로 매우 높고(eda.py), 일반 사용자가 운동 중
    심부 체온을 알기 어렵습니다. 빼도 성능이 떨어지지 않으면 빼는 것이 낫습니다.
    """
    feature_sets = {
        "Body_Temp 포함(7개)": CANDIDATE_FEATURES,
        "Body_Temp 제외(6개)": FEATURE_COLUMNS,
    }
    models = {
        "랜덤 포레스트(max_depth=16, min_samples_leaf=2)": RandomForestRegressor(
            max_depth=16, min_samples_leaf=2, random_state=42
        ),
        "히스토그램 그래디언트 부스팅": HistGradientBoostingRegressor(random_state=42),
    }
    rows = []
    print("\n[특성 선택 실험: Body_Temp 포함 vs 제외, 학습용 5겹 교차검증]")
    for model_name, regressor in models.items():
        for set_name, columns in feature_sets.items():
            numeric = [column for column in columns if column != "Gender"]
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", make_preprocessor(numeric)),
                    ("regressor", regressor),
                ]
            )
            scores = cross_validate(
                pipeline,
                x_train[columns],
                y_train,
                cv=cv,
                scoring={"r2": "r2", "mae": "neg_mean_absolute_error"},
            )
            r2 = scores["test_r2"].mean()
            mae = -scores["test_mae"].mean()
            rows.append(
                {"model": model_name, "features": set_name, "cv_r2": r2, "cv_mae": mae}
            )
            print(f"{model_name} / {set_name}: R² {r2:.4f}, MAE {mae:.4f} kcal")

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).round(4).to_csv(
        RESULT_DIR / "feature_selection.csv", index=False, encoding="utf-8-sig"
    )


def main() -> None:
    # 데이터 검증과 결합은 calorie_data.py의 공용 함수가 담당합니다.
    try:
        data = load_dataset()
    except FileNotFoundError as error:
        print(error)
        return
    print(f"전체 행 수: {len(data)}")

    # 입력 후보 열만 사용해 ID와 정답 값이 입력에 섞이지 않게 합니다.
    # 특성 선택 실험과 최종 모델이 같은 분할을 쓰도록 후보 열 전체로 먼저 나눕니다.
    features = data[CANDIDATE_FEATURES]
    target = data[TARGET_COLUMN]
    x_train_all, x_test_all, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
    )
    print(f"학습용 행 수: {len(x_train_all)}")
    print(f"최종 테스트용 행 수: {len(x_test_all)}")

    # 모든 비교가 같은 학습용 5개 분할로 평가되도록 검증기를 공유합니다.
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    compare_body_temp(x_train_all, y_train, cv)

    # 실험 결과에 따라 이후 단계는 Body_Temp를 뺀 6개 열만 사용합니다.
    x_train = x_train_all[FEATURE_COLUMNS]
    x_test = x_test_all[FEATURE_COLUMNS]
    preprocessor = make_preprocessor(NUMERIC_FEATURES)
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )

    linear_scores = cross_validate(
        pipeline,
        x_train,
        y_train,
        cv=cv,
        scoring={
            "r2": "r2",
            "mae": "neg_mean_absolute_error",
        },
    )
    linear_mean_r2 = linear_scores["test_r2"].mean()
    linear_mean_mae = -linear_scores["test_mae"].mean()

    forest_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", RandomForestRegressor(random_state=42)),
        ]
    )
    forest_search = GridSearchCV(
        estimator=forest_pipeline,
        param_grid={
            "regressor__max_depth": [8, 16],
            "regressor__min_samples_leaf": [2, 5],
        },
        scoring={
            "mae": "neg_mean_absolute_error",
            "r2": "r2",
        },
        refit="mae",
        cv=cv,
    )
    # MAE를 기준으로 최적 설정을 고르고, 그 설정의 두 지표를 가져옵니다.
    forest_search.fit(x_train, y_train)
    best_index = forest_search.best_index_
    forest_mean_mae = -forest_search.best_score_
    forest_mean_r2 = forest_search.cv_results_["mean_test_r2"][best_index]
    best_depth = forest_search.best_params_["regressor__max_depth"]
    best_leaf = forest_search.best_params_["regressor__min_samples_leaf"]

    print(f"선형 회귀 평균 R²: {linear_mean_r2:.4f}")
    print(f"선형 회귀 평균 MAE: {linear_mean_mae:.4f} kcal")
    print(
        "랜덤 포레스트 최적 설정: "
        f"max_depth={best_depth}, min_samples_leaf={best_leaf}"
    )
    print(f"랜덤 포레스트 평균 R²: {forest_mean_r2:.4f}")
    print(f"랜덤 포레스트 평균 MAE: {forest_mean_mae:.4f} kcal")

    # MAE 동점이면 더 단순한 선형 회귀를 선택합니다.
    better_model = (
        "선형 회귀" if linear_mean_mae <= forest_mean_mae else "랜덤 포레스트"
    )
    print(f"평균 MAE가 더 작은 모델: {better_model}")

    # 선택된 파이프라인을 학습용 전체 12,000행으로 학습합니다.
    if better_model == "랜덤 포레스트":
        model = forest_search.best_estimator_
    else:
        model = pipeline.fit(x_train, y_train)

    # 최종 테스트 데이터는 선택이나 튜닝에 쓰지 않고, 여기서 한 번만 평가합니다.
    predictions = model.predict(x_test)
    test_r2 = r2_score(y_test, predictions)
    test_mae = mean_absolute_error(y_test, predictions)
    test_rmse = mean_squared_error(y_test, predictions) ** 0.5
    print("\n최종 테스트 결과")
    print(f"R²: {test_r2:.4f}")
    print(f"MAE: {test_mae:.4f} kcal")
    print(f"RMSE: {test_rmse:.4f} kcal")

    # 저장할 메타데이터는 테스트 데이터가 아닌 학습 데이터에서만 계산합니다.
    numeric_ranges = {
        column: {
            "min": float(x_train[column].min()),
            "max": float(x_train[column].max()),
        }
        for column in NUMERIC_FEATURES
    }
    gender_values = sorted(x_train["Gender"].dropna().unique().tolist())
    model_data = {
        "model": model,
        "feature_columns": FEATURE_COLUMNS,
        "numeric_ranges": numeric_ranges,
        "gender_values": gender_values,
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_data, MODEL_PATH)
    print(f"학습 파이프라인 저장 경로: {MODEL_PATH}")


if __name__ == "__main__":
    main()