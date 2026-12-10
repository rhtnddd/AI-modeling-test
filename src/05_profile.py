"""05. 최종 모델(KMeans, 스케일링 있음, k=4)의 군집별 프로필 + PCA 산점도

사용법 (01_split.py 실행 후, 저장소 맨 위에서):
    python src/05_profile.py

결과:
    results/final_labels_train.csv      Train 종목별 특성과 군집 번호
    results/final_labels_valid.csv      Valid 종목별 특성과 군집 번호 (predict로 배정)
    results/cluster_profile.csv         군집별 종목 수·특성 평균 (Train, Valid)
    results/cluster_centers.csv         군집 중심 (스케일링 전 단위로 되돌린 값)
    results/cluster_pca.png             Train 군집 산점도 (PCA 2차원)

프로필 표의 평균은 사람이 읽기 쉽게 전처리 '전' 값(접수건수는 원래 건수)으로 계산한다.
접수건수는 종목 몇 개가 매우 커서 평균이 끌려가므로 중앙값도 함께 적는다.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from preprocess import RAW_COLS, build_preprocess

SPLIT_DIR = Path("data/split")
RESULT_DIR = Path("results")
SEED = 42
K = 4                       # 학생 결정 (4차시)

COLORS = ["#257de0", "#e07b25", "#2a9d5c", "#b8418f"]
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


def profile(df, part):
    g = df.groupby("군집")
    out = pd.DataFrame({
        "구분": part,
        "종목수": g.size(),
        "종목비율(%)": (g.size() / len(df) * 100).round(1),
        "접수건수_평균": g["접수건수"].mean().round(1),
        "접수건수_중앙값": g["접수건수"].median(),
        "오픈시간대_비율_평균": g["오픈시간대_비율"].mean().round(3),
        "최다일_비율_평균": g["최다일_비율"].mean().round(3),
    })
    out.loc["전체"] = [part, len(df), 100.0, round(df["접수건수"].mean(), 1),
                     df["접수건수"].median(), round(df["오픈시간대_비율"].mean(), 3),
                     round(df["최다일_비율"].mean(), 3)]
    return out


def plot_pca(Z, y, pca):
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for c in range(K):
        m = y == c
        ax.scatter(Z[m, 0], Z[m, 1], s=26, color=COLORS[c], alpha=0.75,
                   edgecolors="white", linewidths=0.6, label=f"군집 {c} ({m.sum()}개)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SUB, length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    r = pca.explained_variance_ratio_ * 100
    ax.set_xlabel(f"PCA 1번 축 (정보의 {r[0]:.1f}%)", color=TEXT_SUB)
    ax.set_ylabel(f"PCA 2번 축 (정보의 {r[1]:.1f}%)", color=TEXT_SUB)
    ax.set_title(f"KMeans k={K} 군집 (Train, PCA 2차원)", color=TEXT, loc="left", fontsize=13)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "cluster_pca.png", dpi=150)
    plt.close(fig)


def main():
    set_korean_font()
    train = pd.read_csv(SPLIT_DIR / "train.csv", index_col="종목코드")
    valid = pd.read_csv(SPLIT_DIR / "valid.csv", index_col="종목코드")
    print(f"[데이터] Train {len(train)}개, Valid {len(valid)}개 종목 (Test는 읽지 않음)\n")

    pipe = Pipeline([("pre", build_preprocess()),
                     ("scale", StandardScaler()),
                     ("model", KMeans(n_clusters=K, random_state=SEED))])
    train = train.assign(군집=pipe.fit_predict(train[RAW_COLS]))   # Train에만 fit
    valid = valid.assign(군집=pipe.predict(valid[RAW_COLS]))        # 만든 군집에 배정

    Xtr = np.asarray(pipe[:-1].transform(train[RAW_COLS]), dtype=float)
    Xva = np.asarray(pipe[:-1].transform(valid[RAW_COLS]), dtype=float)
    print(f"[실루엣] Train {silhouette_score(Xtr, train['군집']):.4f}, "
          f"Valid {silhouette_score(Xva, valid['군집']):.4f}  (03·04의 KMeans k=4와 같아야 함)\n")

    # 군집 중심을 스케일링 전 단위로 되돌려 보기 (로그_접수건수는 로그 값 그대로)
    centers = pipe.named_steps["scale"].inverse_transform(pipe.named_steps["model"].cluster_centers_)
    cols = pipe[:-1].named_steps["pre"].named_steps["clip"].feature_names_in_
    centers = pd.DataFrame(centers, columns=cols).round(3)
    centers["중심의_접수건수(환산)"] = np.expm1(centers["로그_접수건수"]).round(1)
    centers.index.name = "군집"

    prof = pd.concat([profile(train, "Train"), profile(valid, "Valid")])
    prof.index.name = "군집"

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(RESULT_DIR / "final_labels_train.csv", encoding="utf-8-sig")
    valid.to_csv(RESULT_DIR / "final_labels_valid.csv", encoding="utf-8-sig")
    prof.to_csv(RESULT_DIR / "cluster_profile.csv", encoding="utf-8-sig")
    centers.to_csv(RESULT_DIR / "cluster_centers.csv", encoding="utf-8-sig")

    pca = PCA(n_components=2, random_state=SEED).fit(Xtr)       # Train에만 fit
    plot_pca(pca.transform(Xtr), train["군집"].to_numpy(), pca)

    print("[군집별 프로필]")
    print(prof.to_string())
    print("\n[군집 중심 (스케일링 전 단위)]")
    print(centers.to_string())
    print("\n저장 완료: results/cluster_profile.csv, cluster_centers.csv, "
          "final_labels_{train,valid}.csv, cluster_pca.png")


if __name__ == "__main__":
    main()
