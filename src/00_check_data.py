"""00. 데이터 확인: 크기·열·결측·상태값

사용법 (저장소 맨 위에서):
    python src/00_check_data.py data/raw/exam.csv
"""
import sys
from pathlib import Path

import pandas as pd

path = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/exam.csv")

df = None
for enc in ("utf-8-sig", "cp949"):
    try:
        df = pd.read_csv(path, encoding=enc)
        print(f"[인코딩] {enc}")
        break
    except UnicodeDecodeError:
        continue
if df is None:
    sys.exit("인코딩을 읽지 못했습니다 (utf-8-sig, cp949 모두 실패).")

print(f"[크기] {len(df):,}행 × {df.shape[1]}열\n")

info = pd.DataFrame({
    "자료형": df.dtypes.astype(str),
    "결측(%)": df.isna().mean().mul(100).round(2),
    "고유값 수": df.nunique(),
})
print(info.to_string(), "\n")

for col in ["시험합격상태", "최종접수상태", "기자격자여부"]:
    if col in df.columns:
        print(f"[{col} 값 분포]")
        print(df[col].value_counts(dropna=False).to_string(), "\n")

if "접수일시" in df.columns:
    t = pd.to_datetime(df["접수일시"])
    print(f"[접수일시] {t.min()} ~ {t.max()}, 날짜 {t.dt.date.nunique()}개")
    print(f"  분이 00이 아닌 행: {(t.dt.minute != 0).sum():,}건")
