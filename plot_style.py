"""eda.py와 train.py가 함께 쓰는 그래프 스타일 설정."""

import matplotlib

matplotlib.use("Agg")  # 창을 띄우지 않고 파일로만 저장한다.

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402


# 성별 색은 고정한다(여성=파랑, 남성=주황). 색만으로 구분하지 않도록 범례를 항상 함께 둔다.
GENDER_COLORS = {"female": "#257de0", "male": "#f47230"}
GENDER_LABELS = {"female": "여성(female)", "male": "남성(male)"}
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID_COLOR = "#e7e7e7"
AXIS_COLOR = "#c2c2c2"
ACCENT_COLOR = "#257de0"
NEUTRAL_COLOR = "#666666"
REFERENCE_LINE_COLOR = "#191919"

# 운영체제별 한글 글꼴 후보. 설치된 것 중 첫 번째를 사용한다.
KOREAN_FONT_CANDIDATES = [
    "Malgun Gothic",  # Windows
    "Apple SD Gothic Neo",  # macOS
    "AppleGothic",
    "NanumGothic",  # Linux 등
    "Noto Sans CJK KR",
]


def apply_plot_style() -> None:
    installed = {font.name for font in font_manager.fontManager.ttflist}
    korean_font = next(
        (name for name in KOREAN_FONT_CANDIDATES if name in installed), None
    )
    if korean_font is None:
        print("경고: 한글 글꼴을 찾지 못해 그래프의 한글이 깨질 수 있습니다.")
    plt.rcParams.update(
        {
            "font.family": [korean_font or "DejaVu Sans", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "axes.edgecolor": AXIS_COLOR,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "legend.frameon": False,
            "figure.dpi": 100,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
        }
    )
