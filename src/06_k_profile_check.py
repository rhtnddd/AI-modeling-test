"""06. k=2, 3, 4 군집 프로필 비교 (최종 모델 선택 이유 확인용)

사용법 (01_split.py 실행 후, 저장소 맨 위에서):
    python src/06_k_profile_check.py

최종 모델과 같은 설정(KMeans, StandardScaler 있음)으로 k만 바꿔
Train 군집별 종목 수와 특성 평균(전처리 전 값)을 비교한다.

결과:
    results/k_profile_compare.csv
"""
from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from preprocess import RAW_COLS, build_preprocess

SPLIT_DIR = Path("data/split")
RESULT_DIR = Path("results")
SEED = 42
K_LIST = [2, 3, 4]


def main():
    train = pd.read_csv(SPLIT_DIR / "train.csv", index_col="종목코드")
    print(f"[데이터] Train {len(train)}개 종목 (Valid·Test는 읽지 않음)\n")

    tables = []
    for k in K_LIST:
        pipe = Pipeline([("pre", build_preprocess()),
                         ("scale", StandardScaler()),
                         ("model", KMeans(n_clusters=k, random_state=SEED))])
        y = pipe.fit_predict(train[RAW_COLS])                      # Train에만 fit
        g = train.assign(군집=y).groupby("군집")
        t = pd.DataFrame({
            "k": k,
            "종목수": g.size(),
            "접수건수_중앙값": g["접수건수"].median(),
            "오픈시간대_비율_평균": g["오픈시간대_비율"].mean().round(3),
            "최다일_비율_평균": g["최다일_비율"].mean().round(3),
        }).reset_index()
        tables.append(t)
        print(f"[k={k}]")
        print(t.drop(columns="k").to_string(index=False), "\n")

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out = pd.concat(tables)[["k", "군집", "종목수", "접수건수_중앙값",
                             "오픈시간대_비율_평균", "최다일_비율_평균"]]
    out.to_csv(RESULT_DIR / "k_profile_compare.csv", index=False, encoding="utf-8-sig")
    print(f"[Train 전체] 접수건수 중앙값 {train['접수건수'].median()}, "
          f"10시 비율 평균 {train['오픈시간대_비율'].mean():.3f}, "
          f"최다일 비율 평균 {train['최다일_비율'].mean():.3f}")
    print("\n저장 완료: results/k_profile_compare.csv")


if __name__ == "__main__":
    main()
