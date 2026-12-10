"""07. random_state 안정성 확인 (군집 주제에서 Test 대신 하는 확인)

사용법 (01_split.py 실행 후, 저장소 맨 위에서):
    python src/07_stability.py

최종 모델(KMeans, StandardScaler, k=4)을 Train에 대해 random_state만 바꿔 다시 학습하고,
기준 결과(random_state=42)와 군집이 얼마나 같은지 잰다.

- ARI(조정 랜드 지수): 두 군집 결과가 얼마나 같은지. 1이면 완전히 같음, 0 근처면 우연 수준.
  군집 '번호'가 바뀌어도(예: 0번↔2번) 묶인 종목이 같으면 1이 나온다.
- 군집별 유지율: 42번에서 같은 군집이던 종목들이 새 결과에서도 한 군집에 가장 많이 모인 비율.

결과:
    results/stability.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from preprocess import RAW_COLS, build_preprocess

SPLIT_DIR = Path("data/split")
RESULT_DIR = Path("results")
K = 4
BASE_SEED = 42
OTHER_SEEDS = [0, 1, 7, 100, 2024]
NAMES = {0: "무난형", 1: "대형 분산형", 2: "소형 오픈런형", 3: "하루집중형"}  # 학생이 붙인 이름 (42번 기준)


def fit_labels(train, seed):
    pipe = Pipeline([("pre", build_preprocess()),
                     ("scale", StandardScaler()),
                     ("model", KMeans(n_clusters=K, random_state=seed))])
    y = pipe.fit_predict(train[RAW_COLS])                       # Train에만 fit
    X = np.asarray(pipe[:-1].transform(train[RAW_COLS]), dtype=float)
    return y, silhouette_score(X, y)


def main():
    train = pd.read_csv(SPLIT_DIR / "train.csv", index_col="종목코드")
    print(f"[데이터] Train {len(train)}개 종목 (Valid·Test는 읽지 않음)\n")

    base, base_sil = fit_labels(train, BASE_SEED)
    print(f"[기준] random_state={BASE_SEED}: 실루엣 {base_sil:.4f}\n")

    rows = []
    for seed in OTHER_SEEDS:
        y, sil = fit_labels(train, seed)
        row = {"random_state": seed, "실루엣": round(sil, 4),
               "ARI(42번과 일치도)": round(adjusted_rand_score(base, y), 4)}
        for c in range(K):
            members = y[base == c]
            keep = np.bincount(members, minlength=K).max() / len(members)
            row[f"{c}번_{NAMES[c]}_유지율"] = round(keep, 3)
        rows.append(row)

    df = pd.DataFrame(rows)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULT_DIR / "stability.csv", index=False, encoding="utf-8-sig")
    print(df.to_string(index=False))
    print(f"\n[평균] ARI {df['ARI(42번과 일치도)'].mean():.4f}")
    for c in range(K):
        col = f"{c}번_{NAMES[c]}_유지율"
        print(f"  {col}: 평균 {df[col].mean():.3f}, 최저 {df[col].min():.3f}")
    print("\n저장 완료: results/stability.csv")


if __name__ == "__main__":
    main()
