"""03. 스케일링 전후 비교 + 군집 알고리즘 4개 비교

사용법 (01_split.py 실행 후, 저장소 맨 위에서):
    python src/03_cluster_compare.py

하는 일:
    알고리즘 4개 × (스케일링 없음 / StandardScaler) = 실험 8개
    각 실험은 Pipeline(로그 변환 → IQR 클리핑 → [스케일러] → 군집 모델)을 Train에만 fit 한다.
    실루엣 점수는 그 모델이 군집을 나눈 공간(스케일링 했으면 스케일링된 값)에서 잰다.

결과:
    results/scoreboard.csv            실험별 Train·Valid 실루엣 점수
    results/cluster_labels_train.csv  실험별 Train 종목의 군집 번호 (검증용)
    results/cluster_labels_valid.csv  실험별 Valid 종목의 군집 번호 (검증용)

Valid 종목을 군집에 넣는 방법 (Train에서 만든 군집을 그대로 씀):
    KMeans, GaussianMixture : 모델의 predict()
    계층적 군집              : 가장 가까운 Train 군집 중심(평균)에 배정 (predict가 없음)
    DBSCAN                   : eps 안에 있는 가장 가까운 Train 핵심점의 군집, 없으면 노이즈(-1)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import pairwise_distances_argmin_min, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from preprocess import RAW_COLS, build_preprocess

SPLIT_DIR = Path("data/split")
RESULT_DIR = Path("results")

# ── 학생이 정한 값 ───────────────────────────────────────────
K = 4                 # 임시 군집 수 (4차시에 다시 정함)
DBSCAN_EPS = 0.5      # 임시 (4차시에 다시 정함)
DBSCAN_MIN = 5        # 기본값
SEED = 42
# ────────────────────────────────────────────────────────────

MODELS = {
    "KMeans": (lambda: KMeans(n_clusters=K, random_state=SEED),
               f"n_clusters={K}, n_init=auto(기본값)"),
    "계층적(ward)": (lambda: AgglomerativeClustering(n_clusters=K, linkage="ward"),
                    f"n_clusters={K}, linkage=ward"),
    "GaussianMixture": (lambda: GaussianMixture(n_components=K, random_state=SEED),
                        f"n_components={K}, covariance_type=full(기본값)"),
    "DBSCAN": (lambda: DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MIN),
               f"eps={DBSCAN_EPS}, min_samples={DBSCAN_MIN}"),
}


def make_pipe(model, scale):
    steps = [("pre", build_preprocess())]
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)


def assign_valid(name, pipe, Xtr, ytr, Xva, valid_raw):
    """Train에서 만든 군집에 Valid 종목을 배정한다."""
    model = pipe.named_steps["model"]
    if name in ("KMeans", "GaussianMixture"):
        return pipe.predict(valid_raw)          # 전처리(Train 기준) → 모델 predict
    if name == "계층적(ward)":
        labels = np.unique(ytr)
        centers = np.vstack([Xtr[ytr == c].mean(axis=0) for c in labels])
        idx, _ = pairwise_distances_argmin_min(Xva, centers)
        return labels[idx]
    # DBSCAN
    core = model.core_sample_indices_
    if len(core) == 0:
        return np.full(len(Xva), -1)
    idx, dist = pairwise_distances_argmin_min(Xva, Xtr[core])
    return np.where(dist <= model.eps, ytr[core][idx], -1)


def silhouette(X, y):
    """군집이 1개뿐이면 실루엣을 잴 수 없으므로 NaN. 노이즈(-1)도 하나의 군집으로 본다."""
    if len(np.unique(y)) < 2:
        return np.nan
    return silhouette_score(X, y)


def sizes(y):
    s = pd.Series(y).value_counts().sort_index()
    return " / ".join(f"{k}:{v}" for k, v in s.items())


def main():
    train = pd.read_csv(SPLIT_DIR / "train.csv", index_col="종목코드")
    valid = pd.read_csv(SPLIT_DIR / "valid.csv", index_col="종목코드")
    print(f"[데이터] Train {len(train)}개 종목, Valid {len(valid)}개 종목 (Test는 읽지 않음)\n")

    rows, lab_tr, lab_va = [], {}, {}
    for scale in (False, True):
        for name, (make_model, hp) in MODELS.items():
            tag = f"{name}_{'스케일링' if scale else '스케일링없음'}"
            pipe = make_pipe(make_model(), scale)
            ytr = pipe.fit_predict(train[RAW_COLS])        # Train에만 fit

            prep = pipe[:-1]                                # 모델 앞까지의 전처리
            Xtr = np.asarray(prep.transform(train[RAW_COLS]), dtype=float)
            Xva = np.asarray(prep.transform(valid[RAW_COLS]), dtype=float)
            yva = assign_valid(name, pipe, Xtr, ytr, Xva, valid[RAW_COLS])

            s_tr, s_va = silhouette(Xtr, ytr), silhouette(Xva, yva)
            note = f"Train 군집크기 {sizes(ytr)} | Valid 군집크기 {sizes(yva)}"
            if np.isnan(s_tr) or np.isnan(s_va):
                note += " | 군집이 1개뿐이라 실루엣 계산 불가"
            rows.append({
                "실험명": tag, "모델": name, "주요_하이퍼파라미터": hp,
                "스케일링": "StandardScaler" if scale else "없음",
                "train_실루엣": round(s_tr, 4), "valid_실루엣": round(s_va, 4),
                "비고": note,
            })
            lab_tr[tag], lab_va[tag] = ytr, yva
            print(f"{tag:28s} train {s_tr:.4f}  valid {s_va:.4f}  | {note}")

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    board = pd.DataFrame(rows)
    board.to_csv(RESULT_DIR / "scoreboard.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(lab_tr, index=train.index).to_csv(
        RESULT_DIR / "cluster_labels_train.csv", encoding="utf-8-sig")
    pd.DataFrame(lab_va, index=valid.index).to_csv(
        RESULT_DIR / "cluster_labels_valid.csv", encoding="utf-8-sig")

    print("\n[Valid 실루엣 순위]")
    print(board.sort_values("valid_실루엣", ascending=False)
          [["실험명", "train_실루엣", "valid_실루엣"]].to_string(index=False))
    print("\n저장 완료: results/scoreboard.csv, results/cluster_labels_{train,valid}.csv")


if __name__ == "__main__":
    main()
