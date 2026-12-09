"""탐색적 데이터 분석(EDA).

기술통계, IQR 이상치, 상관관계, 운동 시간과 체온, 심박수의 관계를 출력하고
보고서에 쓰는 그래프를 figures/ 폴더에 저장한다.
"""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from calorie_data import FIGURE_DIR, TARGET_COLUMN, load_dataset
from plot_style import (
    NEUTRAL_COLOR,
    GENDER_COLORS,
    GENDER_LABELS,
    TEXT_PRIMARY,
    apply_plot_style,
)


NUMERIC_COLUMNS = [
    "Age",
    "Height",
    "Weight",
    "Duration",
    "Heart_Rate",
    "Body_Temp",
    TARGET_COLUMN,
]
DURATION_BINS = [0, 5, 10, 15, 20, 25, 30]
DURATION_LABELS = ["1~5분", "6~10분", "11~15분", "16~20분", "21~25분", "26~30분"]


def print_section(title: str) -> None:
    print(f"\n[{title}]")


def print_summary(data: pd.DataFrame) -> pd.DataFrame:
    print_section("데이터 크기")
    print(f"{len(data)}행, 입력 후보 7개 열 + 정답 {TARGET_COLUMN}")

    print_section("성별 분포")
    print(data["Gender"].value_counts().to_string())

    print_section("기술통계")
    stats = data[NUMERIC_COLUMNS].describe().T
    print(stats[["mean", "std", "min", "25%", "50%", "75%", "max"]].round(1).to_string())

    # 상자그림 기준(1.5 x IQR)으로 극단값 개수를 센다. 삭제 여부는 값의 범위를 보고 판단한다.
    print_section("IQR 기준 이상치 후보 (Q1 - 1.5IQR 미만 또는 Q3 + 1.5IQR 초과)")
    for column in NUMERIC_COLUMNS:
        q1, q3 = data[column].quantile([0.25, 0.75])
        low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        outside = data[(data[column] < low) | (data[column] > high)][column]
        detail = (
            f", 해당 값 범위 {outside.min():g}~{outside.max():g}" if len(outside) else ""
        )
        print(f"{column:<11} {len(outside):>4}건 (기준 {low:.1f}~{high:.1f}{detail})")

    correlation = data[NUMERIC_COLUMNS].corr()
    print_section(f"{TARGET_COLUMN}와의 상관계수")
    print(
        correlation[TARGET_COLUMN]
        .drop(TARGET_COLUMN)
        .sort_values(ascending=False)
        .round(3)
        .to_string()
    )
    print_section("Duration과의 상관계수")
    print(
        correlation["Duration"]
        .drop(["Duration", TARGET_COLUMN])
        .sort_values(ascending=False)
        .round(3)
        .to_string()
    )

    # 체온은 운동 시간이 길수록 오르는 '결과' 변수인지 확인한다.
    print_section("운동 시간 구간별 체온(Body_Temp, °C)")
    duration_group = pd.cut(data["Duration"], DURATION_BINS, labels=DURATION_LABELS)
    print(
        data.groupby(duration_group, observed=True)["Body_Temp"]
        .agg(["min", "median", "max"])
        .to_string()
    )

    # 소모 칼로리가 '운동 시간 x 분당 소모량' 구조인지 확인한다.
    print_section("분당 소모 칼로리(Calories / Duration)와의 상관계수, 성별")
    rate = data[TARGET_COLUMN] / data["Duration"]
    for gender, group in data.assign(rate=rate).groupby("Gender"):
        values = ", ".join(
            f"{column} {group['rate'].corr(group[column]):.3f}"
            for column in ("Heart_Rate", "Age", "Weight", "Height")
        )
        print(f"{gender}: {values}")
    return correlation


def save_correlation_heatmap(correlation: pd.DataFrame) -> None:
    # 음수=파랑, 0=회색, 양수=빨강의 발산형 색 + 칸마다 숫자 표기
    colormap = LinearSegmentedColormap.from_list(
        "diverging", ["#1757ac", "#efefef", "#ec4647"]
    )
    figure, axis = plt.subplots(figsize=(4.2, 3.4))
    image = axis.imshow(correlation.values, cmap=colormap, vmin=-1, vmax=1)
    axis.set_xticks(range(len(correlation)), correlation.columns, rotation=40, ha="right")
    axis.set_yticks(range(len(correlation)), correlation.index)
    axis.grid(False)
    for row in range(len(correlation)):
        for col in range(len(correlation)):
            value = correlation.iat[row, col]
            axis.text(
                col,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if value < -0.6 else TEXT_PRIMARY,
            )
    colorbar = figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    colorbar.outline.set_visible(False)
    axis.set_title("수치형 변수 간 피어슨 상관계수")
    path = FIGURE_DIR / "eda_correlation.png"
    figure.savefig(path)
    plt.close(figure)
    print(f"저장: {path}")


def save_relationship_plots(data: pd.DataFrame) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(7.2, 2.7))
    # 한 성별이 다른 성별을 덮지 않도록 점을 무작위 순서로 그린다.
    shuffled = data.sample(frac=1, random_state=42)
    colors = shuffled["Gender"].map(GENDER_COLORS)
    rate = shuffled[TARGET_COLUMN] / shuffled["Duration"]
    style = {"s": 2, "alpha": 0.3, "linewidths": 0}

    axes[0].scatter(shuffled["Duration"], shuffled[TARGET_COLUMN], c=colors, **style)
    axes[0].set(title="(a) 운동 시간과 소모 칼로리", xlabel="Duration (분)", ylabel="Calories (kcal)")

    # 성별과 무관한 관계이므로 중립색(회색)으로 그린다.
    axes[1].scatter(
        shuffled["Duration"], shuffled["Body_Temp"], color=NEUTRAL_COLOR, **style
    )
    axes[1].set(title="(b) 운동 시간과 체온", xlabel="Duration (분)", ylabel="Body_Temp (°C)")

    axes[2].scatter(shuffled["Heart_Rate"], rate, c=colors, **style)
    axes[2].set(
        title="(c) 심박수와 분당 소모 칼로리",
        xlabel="Heart_Rate (bpm)",
        ylabel="Calories / Duration (kcal/분)",
    )

    # (a)와 (c)의 색 구분을 설명하는 공통 범례
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=GENDER_COLORS[gender],
                   markersize=5, label=GENDER_LABELS[gender])
        for gender in ("female", "male")
    ]
    figure.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.10))
    figure.tight_layout(w_pad=1.5)
    path = FIGURE_DIR / "eda_relationships.png"
    figure.savefig(path)
    plt.close(figure)
    print(f"저장: {path}")


def main() -> None:
    try:
        data = load_dataset()
    except FileNotFoundError as error:
        print(error)
        return

    correlation = print_summary(data)

    apply_plot_style()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    print_section("그래프 저장")
    save_correlation_heatmap(correlation)
    save_relationship_plots(data)


if __name__ == "__main__":
    main()
