"""02. 탐색 그래프 2개 (Train 데이터만 사용)

사용법 (01_split.py 실행 후, 저장소 맨 위에서):
    python src/02_eda.py

결과:
    results/eda1_hourly.png        시간대별 접수 건수
    results/eda2_feature_map.png   종목별 '오픈시간대 비율' vs '최다일 비율'
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager

SPLIT_DIR = Path("data/split")
RESULT_DIR = Path("results")

COLOR = "#257de0"      # 단일 계열 색
TEXT = "#191919"
TEXT_SUB = "#666666"
GRID = "#e5e5e5"
OPEN_HOUR = 10


def set_korean_font():
    candidates = ["Malgun Gothic", "AppleGothic", "NanumGothic",
                  "Noto Sans CJK KR", "Noto Sans CJK JP"]
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in installed:
            plt.rcParams["font.family"] = name
            break
    else:
        print("※ 한글 폰트를 찾지 못했습니다. 글자가 깨지면 한글 폰트를 설치하세요.")
    plt.rcParams["axes.unicode_minus"] = False


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SUB, length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def eda1_hourly():
    rows = pd.read_csv(SPLIT_DIR / "train_rows.csv", parse_dates=["접수일시"])
    hourly = rows["접수일시"].dt.hour.value_counts().reindex(range(24), fill_value=0)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(hourly.index, hourly.values, width=0.8, color=COLOR)
    style(ax)
    ax.grid(axis="x", visible=False)

    peak = hourly.idxmax()
    share = hourly[peak] / hourly.sum() * 100
    ax.annotate(f"{peak}시대 {hourly[peak]:,}건 ({share:.1f}%)",
                xy=(peak, hourly[peak]), xytext=(peak + 1.5, hourly[peak] * 0.92),
                color=TEXT, fontsize=10)

    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("접수 시간대 (시)", color=TEXT_SUB)
    ax.set_ylabel("접수 건수", color=TEXT_SUB)
    ax.set_title("시간대별 접수 건수 (Train)", color=TEXT, loc="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "eda1_hourly.png", dpi=150)
    plt.close(fig)
    print(f"[EDA1] 가장 많은 시간대: {peak}시 ({share:.1f}%) → results/eda1_hourly.png")


def eda2_feature_map():
    feat = pd.read_csv(SPLIT_DIR / "train.csv", index_col="종목코드")

    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.scatter(feat["오픈시간대_비율"], feat["최다일_비율"],
               s=24, color=COLOR, alpha=0.6, edgecolors="white", linewidths=0.6)
    style(ax)

    ax.axvline(feat["오픈시간대_비율"].median(), color=TEXT_SUB, linewidth=1, linestyle="--")
    ax.axhline(feat["최다일_비율"].median(), color=TEXT_SUB, linewidth=1, linestyle="--")
    ax.text(0.99, 0.01, "점선 = 중앙값", transform=ax.transAxes,
            ha="right", va="bottom", color=TEXT_SUB, fontsize=9)

    ax.set_xlabel(f"오픈시간대({OPEN_HOUR}시대) 접수 비율", color=TEXT_SUB)
    ax.set_ylabel("최다 접수일에 몰린 비율", color=TEXT_SUB)
    ax.set_title(f"종목별 접수 몰림 정도 (Train, {len(feat)}개 종목)",
                 color=TEXT, loc="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "eda2_feature_map.png", dpi=150)
    plt.close(fig)
    corr = feat["오픈시간대_비율"].corr(feat["최다일_비율"])
    print(f"[EDA2] 두 비율의 상관계수: {corr:.3f} → results/eda2_feature_map.png")


def main():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    set_korean_font()
    eda1_hourly()
    eda2_feature_map()


if __name__ == "__main__":
    main()