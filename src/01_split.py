"""01. 시간 기준 Train/Valid/Test 분할 + 종목별 특성 만들기 + 결측·이상치 처리

사용법 (저장소 맨 위에서):
    python src/01_split.py

결과:
    data/split/{train,valid,test}_rows.csv  접수 1건 단위 (분할만 한 원본)
    data/split/{train,valid,test}.csv       종목 1개 단위 특성 3개 (전처리 전, 군집 입력)
    results/preprocess_params.json          Train에서 구한 전처리 기준값 (IQR 경계)
    results/train_preprocessed.csv          Train에 Pipeline을 적용한 결과 (검증용)

전처리(로그 변환 → IQR 클리핑)는 src/preprocess.py 의 Pipeline 으로 묶여 있고,
Train 에서만 fit 한다. 군집 단계에서는 이 Pipeline 뒤에 스케일러·모델을 붙인다.
"""
import json
from pathlib import Path

import pandas as pd

from preprocess import OUT_COLS, RAW_COLS, build_preprocess

RAW = Path("data/raw/exam.csv")
SPLIT_DIR = Path("data/split")
RESULT_DIR = Path("results")

# ── 학생이 정하는 값 ─────────────────────────────────────────
TRAIN_END = "2025-07-01"   # 이 날짜 전: Train  (2024-12 ~ 2025-06)
VALID_END = "2025-10-01"   # 이 날짜 전: Valid  (2025-07 ~ 2025-09), 이후: Test
OPEN_HOUR = 10             # '열리자마자'로 볼 시간대 (데이터에서 10시대 접수가 가장 많음)
MIN_COUNT = 30             # 이 건수 미만 종목은 비율이 불안정해서 제외 (학생이 근거를 정해 바꿀 것)
# ────────────────────────────────────────────────────────────

USE_COLS = ["접수일시", "종목코드"]


def load_raw():
    df = pd.read_csv(RAW, encoding="utf-8-sig")
    print(f"[원본] {len(df):,}행 × {df.shape[1]}열")

    # 결측 현황 보고 (사용하지 않는 열도 보여 줌)
    miss = df.isna().mean().mul(100).round(2)
    print("[결측 비율(%)]")
    print(miss.to_string())

    # 결측 처리: 특성에 쓰는 열은 접수일시·종목코드 두 개뿐
    df = df[USE_COLS].copy()
    df["접수일시"] = pd.to_datetime(df["접수일시"], errors="coerce")
    before = len(df)
    df = df.dropna(subset=USE_COLS)
    print(f"[결측 처리] 접수일시·종목코드 결측/형식오류 행 제거: {before - len(df):,}건")
    print("  (나머지 열은 특성에 쓰지 않으므로 대체하지 않음: "
          "최종접수상태=값 1개, 장애구분=99.9% 결측, 기자격자여부=Y 31건, "
          "시험합격상태=접수 이후 값(누수))\n")
    return df


def split_by_time(df):
    t = df["접수일시"]
    parts = {
        "train": df[t < TRAIN_END],
        "valid": df[(t >= TRAIN_END) & (t < VALID_END)],
        "test": df[t >= VALID_END],
    }
    for name, part in parts.items():
        print(f"[분할] {name:5s}: {len(part):6,}건  "
              f"({part['접수일시'].min():%Y-%m-%d} ~ {part['접수일시'].max():%Y-%m-%d})")
    print()
    return parts


def make_features(rows):
    """종목 1개 = 1행. 특성 3개를 만든다."""
    rows = rows.assign(
        날짜=rows["접수일시"].dt.date,
        오픈시간대=(rows["접수일시"].dt.hour == OPEN_HOUR).astype(int),
    )
    g = rows.groupby("종목코드")
    feat = pd.DataFrame({
        "접수건수": g.size(),
        "오픈시간대_비율": g["오픈시간대"].mean(),
        # 종목별로 접수가 가장 많았던 날의 건수 ÷ 그 종목 전체 건수
        "최다일_비율": g["날짜"].agg(lambda s: s.value_counts().iloc[0] / len(s)),
    })
    return feat


def main():
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_raw()
    parts = split_by_time(df)

    for name, part in parts.items():
        part.to_csv(SPLIT_DIR / f"{name}_rows.csv", index=False, encoding="utf-8-sig")

    feats = {name: make_features(part) for name, part in parts.items()}

    # ── 이상치 처리 1: 건수가 너무 적은 종목 제거 ──
    for name in feats:
        n_before = len(feats[name])
        feats[name] = feats[name][feats[name]["접수건수"] >= MIN_COUNT].copy()
        print(f"[소규모 종목 제거] {name:5s}: {n_before}개 → {len(feats[name])}개 "
              f"(접수 {MIN_COUNT}건 미만 {n_before - len(feats[name])}개 제외)")
    print()

    # ── 이상치 처리 2: Pipeline(로그 변환 → IQR 클리핑)을 Train에만 fit ──
    pre = build_preprocess()
    pre.fit(feats["train"][RAW_COLS])          # 기준값은 Train에서만 구함
    clip = pre.named_steps["clip"]

    params = {"OPEN_HOUR": OPEN_HOUR, "MIN_COUNT": MIN_COUNT,
              "TRAIN_END": TRAIN_END, "VALID_END": VALID_END, "clip": {}}
    for col in OUT_COLS:
        params["clip"][col] = {"low": float(clip.low_[col]), "high": float(clip.high_[col])}

    # 범위 밖 개수 보고 (Test는 저장만 하고 개수도 세지 않음)
    for name in ["train", "valid"]:
        logged = pre.named_steps["log"].transform(feats[name][RAW_COLS])
        for col in OUT_COLS:
            low, high = clip.low_[col], clip.high_[col]
            n_out = int(((logged[col] < low) | (logged[col] > high)).sum())
            print(f"[IQR 클리핑] {col:10s} {name:5s}: 범위 밖 {n_out}개 → "
                  f"[{low:.3f}, {high:.3f}]로 맞춤")
    print()

    # 분할 파일에는 전처리 전 특성 3개만 저장 (전처리는 Pipeline이 매번 다시 적용)
    for name, feat in feats.items():
        feat[RAW_COLS].to_csv(SPLIT_DIR / f"{name}.csv", encoding="utf-8-sig")

    train_pre = pre.transform(feats["train"][RAW_COLS])
    train_pre.index = feats["train"].index
    train_pre.to_csv(RESULT_DIR / "train_preprocessed.csv", encoding="utf-8-sig")

    with open(RESULT_DIR / "preprocess_params.json", "w", encoding="utf-8") as f:
        json.dump(params, f, ensure_ascii=False, indent=2)

    print("[Train 특성 요약]")
    print(train_pre.describe().round(3).to_string())
    print("\n저장 완료: data/split/, results/preprocess_params.json")
    print("※ 스케일링(StandardScaler)은 군집 단계에서 이 Pipeline 뒤에 붙여 Train에만 fit 합니다.")


if __name__ == "__main__":
    main()