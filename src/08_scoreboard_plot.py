"""08. 순위표 막대그래프 (보고서 필수 그림)

사용법 (03_cluster_compare.py 실행 후, 저장소 맨 위에서):
    python src/08_scoreboard_plot.py

results/scoreboard.csv 의 실험 8개를 Valid 실루엣 순으로 정렬해
Train·Valid 실루엣을 나란히 막대로 그린다.

결과:
    results/scoreboard_bar.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

RESULT_DIR = Path("results")
TRAIN_COLOR, VALID_COLOR = "#9cc3f0", "#257de0"
TEXT, TEXT_SUB, GRID = "#191919", "#666666", "#e5e5e5"


def set_korean_font():
    candidates = ["Malgun Gothic", "AppleGothic", "NanumGothic",
                  "Noto Sans CJK KR", "Noto Sans CJK JP"]
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in installed:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False


def main():
    set_korean_font()
    board = pd.read_csv(RESULT_DIR / "scoreboard.csv")
    board = board.sort_values("valid_실루엣", ascending=True)     # 위에서부터 1위
    labels = board["모델"] + " · " + board["스케일링"].map({"없음": "스케일링 없음",
                                                           "StandardScaler": "스케일링"})
    y = np.arange(len(board))

    fig, ax = plt.subplots(figsize=(9, 5.5))
    h = 0.38
    ax.barh(y + h / 2, board["valid_실루엣"], height=h, color=VALID_COLOR, label="Valid")
    ax.barh(y - h / 2, board["train_실루엣"], height=h, color=TRAIN_COLOR, label="Train")
    for yi, v in zip(y, board["valid_실루엣"]):
        ax.text(v + (0.01 if v >= 0 else -0.01), yi + h / 2, f"{v:.3f}",
                va="center", ha="left" if v >= 0 else "right", fontsize=8.5, color=TEXT)

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.axvline(0, color=TEXT_SUB, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SUB, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("실루엣 점수 (클수록 잘 나뉨)", color=TEXT_SUB)
    ax.set_title("실험 8개 순위표 (Valid 실루엣 순, k=4)", color=TEXT, loc="left", fontsize=13)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "scoreboard_bar.png", dpi=150)
    plt.close(fig)
    print("저장 완료: results/scoreboard_bar.png")


if __name__ == "__main__":
    main()
