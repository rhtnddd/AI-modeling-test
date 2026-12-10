"""04. k(군집 수) 탐색: 엘보 + Train·Valid 실루엣

사용법 (01_split.py 실행 후, 저장소 맨 위에서):
    python src/04_k_search.py

설정 (학생 결정): KMeans, 계층(ward), 둘 다 StandardScaler 있음, k = 2~10
각 k마다 Pipeline(로그 → IQR 클리핑 → StandardScaler → 모델)을 Train에만 fit 한다.

엘보 지표 = 군집 안 제곱합(WCSS): 각 종목과 자기 군집 중심 사이 거리의 제곱을 모두 더한 값.
           작을수록 군집이 촘촘하다. k가 커지면 항상 줄어들기 때문에 '꺾이는 곳'을 본다.

결과:
    results/k_search.csv               k별 WCSS, Train·Valid 실루엣
    results/k_elbow.png                엘보 그래프
    results/k_silhouette.png           Train·Valid 실루엣 그래프
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import pairwise_distances_argmin_min, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from preprocess import RAW_COLS, build_preprocess

SPLIT_DIR = Path("data/split")
RESULT_DIR = Path("results")
SEED = 42
K_RANGE = range(2, 11)      # 학생 결정: k = 2~10

MODELS = {
    "KMeans": lambda k: KMeans(n_clusters=k, random_state=SEED),
    "계층(ward)": lambda k: AgglomerativeClustering(n_clusters=k, linkage="ward"),
}
COLORS = {"KMeans": "#257de0", "계층(ward)": "#e07b25"}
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


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SUB, length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def wcss(X, y):
    """군집 안 제곱합: 종목과 자기 군집 평균 사이 거리 제곱의 합"""
    return float(sum(((X[y == c] - X[y == c].mean(axis=0)) ** 2).sum() for c in np.unique(y)))


def run_one(name, k, train, valid):
    pipe = Pipeline([("pre", build_preprocess()),
                     ("scale", StandardScaler()),
                     ("model", MODELS[name](k))])
    ytr = pipe.fit_predict(train[RAW_COLS])                 # Train에만 fit
    prep = pipe[:-1]
    Xtr = np.asarray(prep.transform(train[RAW_COLS]), dtype=float)
    Xva = np.asarray(prep.transform(valid[RAW_COLS]), dtype=float)

    if name == "KMeans":
        yva = pipe.predict(valid[RAW_COLS])
    else:  # 계층 군집은 predict가 없어서, 가장 가까운 Train 군집 중심에 배정 (03과 같은 방법)
        labels = np.unique(ytr)
        centers = np.vstack([Xtr[ytr == c].mean(axis=0) for c in labels])
        yva = labels[pairwise_distances_argmin_min(Xva, centers)[0]]

    s_va = silhouette_score(Xva, yva) if len(np.unique(yva)) > 1 else np.nan
    return {"모델": name, "k": k, "train_WCSS": round(wcss(Xtr, ytr), 2),
            "train_실루엣": round(silhouette_score(Xtr, ytr), 4),
            "valid_실루엣": round(s_va, 4),
            "valid_군집수": int(len(np.unique(yva)))}


def plot_elbow(df):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, g in df.groupby("모델", sort=False):
        ax.plot(g["k"], g["train_WCSS"], marker="o", color=COLORS[name], label=name)
    style(ax)
    ax.set_xticks(list(K_RANGE))
    ax.set_xlabel("군집 수 k", color=TEXT_SUB)
    ax.set_ylabel("군집 안 제곱합 (작을수록 촘촘)", color=TEXT_SUB)
    ax.set_title("엘보 그래프 (Train, 스케일링 있음)", color=TEXT, loc="left", fontsize=13)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "k_elbow.png", dpi=150)
    plt.close(fig)


def plot_silhouette(df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, (name, g) in zip(axes, df.groupby("모델", sort=False)):
        ax.plot(g["k"], g["train_실루엣"], marker="o", color=COLORS[name], label="Train")
        ax.plot(g["k"], g["valid_실루엣"], marker="o", color=COLORS[name],
                linestyle="--", alpha=0.7, label="Valid")
        style(ax)
        ax.set_xticks(list(K_RANGE))
        ax.set_xlabel("군집 수 k", color=TEXT_SUB)
        ax.set_title(name, color=TEXT, loc="left", fontsize=12)
        ax.legend(frameon=False)
    axes[0].set_ylabel("실루엣 점수 (클수록 잘 나뉨)", color=TEXT_SUB)
    fig.suptitle("k별 실루엣 점수 (스케일링 있음)", color=TEXT, x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "k_silhouette.png", dpi=150)
    plt.close(fig)


def main():
    set_korean_font()
    train = pd.read_csv(SPLIT_DIR / "train.csv", index_col="종목코드")
    valid = pd.read_csv(SPLIT_DIR / "valid.csv", index_col="종목코드")
    print(f"[데이터] Train {len(train)}개, Valid {len(valid)}개 종목 (Test는 읽지 않음)\n")

    df = pd.DataFrame([run_one(name, k, train, valid) for name in MODELS for k in K_RANGE])
    df["차이(train-valid)"] = (df["train_실루엣"] - df["valid_실루엣"]).round(4)

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULT_DIR / "k_search.csv", index=False, encoding="utf-8-sig")
    plot_elbow(df)
    plot_silhouette(df)

    print(df.to_string(index=False))
    print()
    for name, g in df.groupby("모델", sort=False):
        b_tr = g.loc[g["train_실루엣"].idxmax()]
        b_va = g.loc[g["valid_실루엣"].idxmax()]
        print(f"[{name}] Train 실루엣 최고 k={int(b_tr['k'])} ({b_tr['train_실루엣']:.4f}), "
              f"Valid 실루엣 최고 k={int(b_va['k'])} ({b_va['valid_실루엣']:.4f})")
    print("\n저장 완료: results/k_search.csv, results/k_elbow.png, results/k_silhouette.png")


if __name__ == "__main__":
    main()
