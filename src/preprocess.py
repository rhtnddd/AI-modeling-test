"""전처리 Pipeline (로그 변환 → IQR 클리핑)

01_split.py와 이후 군집 단계에서 같이 쓴다.
기준값(IQR 경계)은 fit()을 부른 데이터, 즉 Train에서만 구한다.
군집 단계에서는 여기에 StandardScaler와 군집 모델을 이어 붙인다.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

# 군집에 쓰는 특성 3개 (Pipeline에 넣는 순서)
RAW_COLS = ["접수건수", "오픈시간대_비율", "최다일_비율"]
OUT_COLS = ["로그_접수건수", "오픈시간대_비율", "최다일_비율"]


def log_count(X):
    """접수건수만 log(1+x)로 바꾼다. 건수 차이가 너무 커서(수십~수천) 줄이는 것."""
    X = pd.DataFrame(X, columns=RAW_COLS).copy()
    X["접수건수"] = np.log1p(X["접수건수"])
    return X.rename(columns={"접수건수": "로그_접수건수"})


class IQRClipper(BaseEstimator, TransformerMixin):
    """fit 할 때 열마다 [Q1 - k*IQR, Q3 + k*IQR] 경계를 구하고,
    transform 할 때 그 경계 밖의 값을 경계값으로 맞춘다."""

    def __init__(self, k=1.5):
        self.k = k

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        q1, q3 = X.quantile(0.25), X.quantile(0.75)
        iqr = q3 - q1
        self.low_ = q1 - self.k * iqr
        self.high_ = q3 + self.k * iqr
        self.feature_names_in_ = np.array(X.columns)
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.feature_names_in_)
        return X.clip(self.low_, self.high_, axis=1)

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


def build_preprocess():
    return Pipeline([
        ("log", FunctionTransformer(log_count)),
        ("clip", IQRClipper(k=1.5)),
    ])
