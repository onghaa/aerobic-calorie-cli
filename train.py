"""소모 칼로리 예측 모델을 만들고 저장하는 스크립트.

1. 데이터를 학습용 80% / 최종 테스트용 20%로 나눈다.
2. 특성 선택 실험: Body_Temp를 넣을 때와 뺄 때를 교차검증으로 비교한다.
3. 회귀 알고리즘 8종을 GridSearchCV로 각각 튜닝하고, 같은 5겹 분할의 평균 MAE로 비교한다.
4. MAE가 가장 작은 모델을 최종 테스트 데이터에서 한 번만 평가한다.
5. 모델과 입력 범위를 joblib으로 저장하고, 비교 결과와 그래프를 파일로 남긴다.
"""

import json
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from calorie_data import (
    CANDIDATE_FEATURES,
    FEATURE_COLUMNS,
    FIGURE_DIR,
    MODEL_PATH,
    NUMERIC_FEATURES,
    RESULT_DIR,
    TARGET_COLUMN,
    load_dataset,
)
from plot_style import ACCENT_COLOR, REFERENCE_LINE_COLOR, apply_plot_style


# 과제 기준 "정확도 80% 이상". 회귀 문제이므로 강의 예제와 같이 결정계수 R²로 판단한다.
ACCURACY_THRESHOLD = 0.80
# 보조 지표: 예측값이 실제값의 ±10% 안에 들어온 비율
RELATIVE_TOLERANCE = 0.10
SCORING = {
    "mae": "neg_mean_absolute_error",
    "r2": "r2",
    "rmse": "neg_root_mean_squared_error",
}


def make_preprocessor(numeric_columns: list[str], scale: bool = False) -> ColumnTransformer:
    # 성별은 0/1 한 열로 원-핫 인코딩한다. 거리나 계수를 쓰는 모델은 수치형 열을 표준화한다.
    return ColumnTransformer(
        transformers=[
            ("gender", OneHotEncoder(drop="if_binary"), ["Gender"]),
            ("numeric", StandardScaler() if scale else "passthrough", numeric_columns),
        ]
    )


def make_pipeline(regressor, scale: bool) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", make_preprocessor(NUMERIC_FEATURES, scale)),
            ("regressor", regressor),
        ]
    )


def build_candidates() -> list[tuple[str, Pipeline, dict]]:
    """(이름, 파이프라인, 탐색할 하이퍼파라미터) 목록."""
    polynomial = Pipeline(
        steps=[
            ("preprocessor", make_preprocessor(NUMERIC_FEATURES, scale=True)),
            ("poly", PolynomialFeatures(include_bias=False)),
            ("regressor", LinearRegression()),
        ]
    )
    return [
        ("선형 회귀", make_pipeline(LinearRegression(), scale=True), {}),
        (
            "릿지 회귀",
            make_pipeline(Ridge(), scale=True),
            {"regressor__alpha": [0.1, 1.0, 10.0]},
        ),
        (
            "K-최근접 이웃",
            make_pipeline(KNeighborsRegressor(), scale=True),
            {
                "regressor__n_neighbors": [5, 10, 20],
                "regressor__weights": ["uniform", "distance"],
            },
        ),
        (
            "결정 트리",
            make_pipeline(DecisionTreeRegressor(random_state=42), scale=False),
            {"regressor__max_depth": [8, 12, 16], "regressor__min_samples_leaf": [1, 5]},
        ),
        (
            "랜덤 포레스트",
            make_pipeline(RandomForestRegressor(random_state=42), scale=False),
            {"regressor__max_depth": [16, None], "regressor__min_samples_leaf": [1, 2]},
        ),
        (
            "그래디언트 부스팅",
            make_pipeline(GradientBoostingRegressor(random_state=42), scale=False),
            {"regressor__n_estimators": [100, 300], "regressor__max_depth": [3, 5]},
        ),
        (
            "히스토그램 그래디언트 부스팅",
            make_pipeline(HistGradientBoostingRegressor(random_state=42), scale=False),
            {"regressor__max_iter": [100, 300]},
        ),
        # 소모 칼로리는 운동 시간에 분당 소모량(심박수, 나이, 체중에 따라 다름)을 곱한 구조이므로
        # 변수 간 곱(상호작용) 항을 만드는 다항 회귀를 후보로 넣고 차수를 탐색한다.
        ("다항 회귀", polynomial, {"poly__degree": [1, 2, 3, 4]}),
    ]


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
    print("\n[1단계] 특성 선택 실험: Body_Temp 포함 vs 제외 (학습용 5겹 교차검증)")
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
            print(f"  {model_name} / {set_name}: R² {r2:.4f}, MAE {mae:.4f} kcal")

    pd.DataFrame(rows).round(4).to_csv(
        RESULT_DIR / "feature_selection.csv", index=False, encoding="utf-8-sig"
    )


def compare_algorithms(
    x_train: pd.DataFrame, y_train: pd.Series, cv: KFold
) -> tuple[pd.DataFrame, dict[str, GridSearchCV]]:
    print("\n[2단계] 회귀 알고리즘 비교 (각 알고리즘을 GridSearchCV로 튜닝, 학습용 5겹 교차검증)")
    rows = []
    details = []  # 모든 하이퍼파라미터 조합의 결과(튜닝 근거)
    searches = {}
    for name, pipeline, grid in build_candidates():
        started = time.perf_counter()
        search = GridSearchCV(
            pipeline,
            param_grid=grid,
            scoring=SCORING,
            refit="mae",
            cv=cv,
            return_train_score=True,
        )
        search.fit(x_train, y_train)
        best = search.best_index_
        results = search.cv_results_
        params = {key.split("__")[-1]: value for key, value in search.best_params_.items()}
        row = {
            "model": name,
            "best_params": ", ".join(f"{k}={v}" for k, v in params.items()) or "-",
            "cv_r2": results["mean_test_r2"][best],
            "cv_mae": -results["mean_test_mae"][best],
            "cv_rmse": -results["mean_test_rmse"][best],
            "train_r2": results["mean_train_r2"][best],
            "seconds": time.perf_counter() - started,
        }
        rows.append(row)
        searches[name] = search
        for index, combination in enumerate(results["params"]):
            details.append(
                {
                    "model": name,
                    "params": ", ".join(
                        f"{key.split('__')[-1]}={value}" for key, value in combination.items()
                    )
                    or "-",
                    "cv_r2": results["mean_test_r2"][index],
                    "cv_mae": -results["mean_test_mae"][index],
                    "train_r2": results["mean_train_r2"][index],
                }
            )
        print(
            f"  {name:<16} R² {row['cv_r2']:.5f}  MAE {row['cv_mae']:7.4f}  "
            f"RMSE {row['cv_rmse']:7.4f}  학습 R² {row['train_r2']:.5f}  "
            f"[{row['best_params']}] ({row['seconds']:.1f}초)"
        )

    table = pd.DataFrame(rows).sort_values("cv_mae").reset_index(drop=True)
    table.round({"cv_r2": 5, "cv_mae": 4, "cv_rmse": 4, "train_r2": 5, "seconds": 1}).to_csv(
        RESULT_DIR / "model_comparison.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(details).round({"cv_r2": 6, "cv_mae": 4, "train_r2": 6}).to_csv(
        RESULT_DIR / "grid_search_details.csv", index=False, encoding="utf-8-sig"
    )
    return table, searches


def save_test_figure(y_test: pd.Series, predictions: np.ndarray, model_name: str) -> None:
    apply_plot_style()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    residuals = predictions - y_test.to_numpy()
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))

    limit = [0, max(y_test.max(), predictions.max()) * 1.03]
    axes[0].scatter(
        y_test, predictions, s=4, alpha=0.5, color=ACCENT_COLOR, linewidths=0, label="테스트 데이터"
    )
    axes[0].plot(
        limit, limit, color=REFERENCE_LINE_COLOR, linewidth=0.8, linestyle="--",
        label="예측 = 실제", zorder=3,
    )
    axes[0].set(
        xlim=limit,
        ylim=limit,
        title="(a) 최종 테스트: 실제값과 예측값",
        xlabel="실제 Calories (kcal)",
        ylabel="예측 Calories (kcal)",
    )
    axes[0].legend(loc="upper left")

    axes[1].hist(residuals, bins=40, color=ACCENT_COLOR, edgecolor="white", linewidth=0.5)
    axes[1].set(
        title="(b) 잔차(예측 - 실제) 분포",
        xlabel="잔차 (kcal)",
        ylabel="데이터 수",
    )
    figure.suptitle(f"최종 모델: {model_name}", fontsize=9, y=1.02)
    figure.tight_layout(w_pad=2)
    path = FIGURE_DIR / "test_prediction.png"
    figure.savefig(path)
    plt.close(figure)
    print(f"그래프 저장: {path}")


def compute_input_limits(x_train: pd.DataFrame) -> dict:
    """앱이 학습 데이터에 없던 입력 조합을 거르도록 학습 데이터에서 범위를 계산합니다.

    변수마다 범위를 따로 확인하면 '키 218cm + 체중 36kg'이나 '30분 동안 심박수 67bpm'처럼
    실제 데이터에는 없는 조합도 통과합니다. 다항 회귀는 이런 조합에서 음수 칼로리 같은
    비현실적인 값을 낼 수 있으므로, 성별별 키, 체중, BMI 범위와 운동 시간별 심박수 범위를
    함께 저장합니다.
    """
    bmi = x_train["Weight"] / (x_train["Height"] / 100) ** 2
    by_gender = {}
    for gender, group in x_train.assign(BMI=bmi).groupby("Gender"):
        by_gender[gender] = {
            column: [float(group[column].min()), float(group[column].max())]
            for column in ("Height", "Weight", "BMI")
        }

    # 운동 시간(정수 분)별 심박수 범위. 표본 변동을 줄이려고 앞뒤 1분을 함께 본다.
    minutes = x_train["Duration"].round().astype(int)
    per_minute = x_train.groupby(minutes)["Heart_Rate"].agg(["min", "max"])
    heart_rate_by_minute = {}
    for minute in per_minute.index:
        window = per_minute.loc[minute - 1 : minute + 1]
        heart_rate_by_minute[int(minute)] = [
            float(window["min"].min()),
            float(window["max"].max()),
        ]
    return {"by_gender": by_gender, "heart_rate_by_minute": heart_rate_by_minute}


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
    x_train_all, x_test_all, y_train, y_test = train_test_split(
        data[CANDIDATE_FEATURES],
        data[TARGET_COLUMN],
        test_size=0.2,
        random_state=42,
    )
    print(f"학습용 행 수: {len(x_train_all)}, 최종 테스트용 행 수: {len(x_test_all)}")
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    # 모든 비교가 같은 학습용 5개 분할로 평가되도록 검증기를 공유합니다.
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    compare_body_temp(x_train_all, y_train, cv)

    # 실험 결과에 따라 이후 단계는 Body_Temp를 뺀 6개 열만 사용합니다.
    x_train = x_train_all[FEATURE_COLUMNS]
    x_test = x_test_all[FEATURE_COLUMNS]
    table, searches = compare_algorithms(x_train, y_train, cv)

    best_name = table.loc[0, "model"]
    search = searches[best_name]
    model = search.best_estimator_  # 최적 설정으로 학습용 데이터 전체(12,000행)에 다시 학습된 모델
    print(f"\n교차검증 평균 MAE가 가장 작은 모델: {best_name} [{table.loc[0, 'best_params']}]")

    # 최종 테스트 데이터는 선택이나 튜닝에 쓰지 않고, 여기서 한 번만 평가합니다.
    predictions = model.predict(x_test)
    train_r2 = r2_score(y_train, model.predict(x_train))
    test_r2 = r2_score(y_test, predictions)
    test_mae = mean_absolute_error(y_test, predictions)
    test_rmse = mean_squared_error(y_test, predictions) ** 0.5
    within_tolerance = float(
        (np.abs(predictions - y_test) <= RELATIVE_TOLERANCE * y_test).mean()
    )
    passed = test_r2 >= ACCURACY_THRESHOLD

    print("\n[3단계] 최종 테스트 결과 (3,000행, 학습과 튜닝에 사용하지 않은 데이터)")
    print(f"  학습 데이터 R²: {train_r2:.5f} / 테스트 데이터 R²: {test_r2:.5f}")
    print(f"  MAE: {test_mae:.4f} kcal, RMSE: {test_rmse:.4f} kcal")
    print(f"  실제값의 ±{RELATIVE_TOLERANCE:.0%} 안에 든 예측 비율: {within_tolerance:.1%}")
    print(
        f"  과제 기준(정확도 {ACCURACY_THRESHOLD:.0%} 이상, 회귀이므로 R²로 판단): "
        f"R² {test_r2:.5f}로 {'충족' if passed else '미충족'}"
    )

    metrics = {
        "model": best_name,
        "best_params": table.loc[0, "best_params"],
        "features": FEATURE_COLUMNS,
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "train_r2": round(train_r2, 6),
        "test_r2": round(test_r2, 6),
        "test_mae": round(test_mae, 4),
        "test_rmse": round(test_rmse, 4),
        "test_within_10_percent": round(within_tolerance, 4),
        "accuracy_threshold_r2": ACCURACY_THRESHOLD,
        "accuracy_passed": bool(passed),
    }
    (RESULT_DIR / "final_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    save_test_figure(y_test, predictions, f"{best_name} [{table.loc[0, 'best_params']}]")

    # 앱의 입력 검증에 쓸 범위는 테스트 데이터가 아닌 학습 데이터에서만 계산합니다.
    model_data = {
        "model": model,
        "model_name": best_name,
        "feature_columns": FEATURE_COLUMNS,
        "numeric_ranges": {
            column: {
                "min": float(x_train[column].min()),
                "max": float(x_train[column].max()),
            }
            for column in NUMERIC_FEATURES
        },
        "gender_values": sorted(x_train["Gender"].unique().tolist()),
        "input_limits": compute_input_limits(x_train),
        "metrics": metrics,
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_data, MODEL_PATH)
    print(f"모델 저장: {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
