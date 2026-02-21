"""Tickデータから特徴量を生成するモジュール.

エッジ探索（2025/01/05〜2025/12/25）で使用する。
スプレッド、注文フロー不均衡、マイクロストラクチャー特徴量を計算する。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_spread(df: pd.DataFrame) -> pd.Series:
    """Bid/Askスプレッドを計算."""
    return df["ask_price"] - df["bid_price"]


def compute_mid_price(df: pd.DataFrame) -> pd.Series:
    """中間価格を計算."""
    return (df["bid_price"] + df["ask_price"]) / 2


def compute_mid_returns(df: pd.DataFrame, lag: int = 1) -> pd.Series:
    """中間価格のリターンを計算."""
    mid = compute_mid_price(df)
    return mid.pct_change(lag)


def compute_spread_stats_by_hour(df: pd.DataFrame) -> pd.DataFrame:
    """時間帯別のスプレッド統計."""
    spread = compute_spread(df)
    hour = df.index.hour
    stats = spread.groupby(hour).agg(["mean", "median", "std", "min", "max"])
    stats.index.name = "hour_utc"
    return stats


def compute_spread_stats_by_weekday(df: pd.DataFrame) -> pd.DataFrame:
    """曜日別のスプレッド統計."""
    spread = compute_spread(df)
    weekday = df.index.dayofweek
    stats = spread.groupby(weekday).agg(["mean", "median", "std"])
    stats.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    stats.index.name = "weekday"
    return stats


def compute_tick_direction(df: pd.DataFrame) -> pd.Series:
    """Tick方向（uptick=1, downtick=-1, unchanged=0）."""
    mid = compute_mid_price(df)
    diff = mid.diff()
    return np.sign(diff).fillna(0).astype(int)


def compute_order_flow_imbalance(
    df: pd.DataFrame,
    window: int = 100,
) -> pd.Series:
    """注文フロー不均衡（OFI）を計算.

    Tickの方向をウィンドウで累積して不均衡を測定する。
    正 = 買い圧力優勢、負 = 売り圧力優勢
    """
    direction = compute_tick_direction(df)
    return direction.rolling(window=window).sum() / window


def compute_price_reversal(
    df: pd.DataFrame,
    forward_ticks: int = 50,
) -> pd.Series:
    """価格リバージョンの度合い.

    直近のリターンに対して、forward_ticks先のリターンが逆方向かを測定。
    """
    mid = compute_mid_price(df)
    past_ret = mid.pct_change(forward_ticks)
    future_ret = mid.pct_change(forward_ticks).shift(-forward_ticks)
    return -(past_ret * future_ret)


def compute_volatility(
    df: pd.DataFrame,
    window: int = 500,
) -> pd.Series:
    """ローリングボラティリティ（中間価格リターンの標準偏差）."""
    returns = compute_mid_returns(df)
    return returns.rolling(window=window).std()


def compute_momentum(
    df: pd.DataFrame,
    window: int = 200,
) -> pd.Series:
    """モメンタム（ウィンドウ期間のリターン）."""
    mid = compute_mid_price(df)
    return mid.pct_change(window)


def compute_session_label(df: pd.DataFrame) -> pd.Series:
    """取引セッションのラベル（UTC時間基準）.

    - Tokyo: 00:00-08:00 UTC
    - London: 08:00-16:00 UTC
    - NewYork: 13:00-22:00 UTC（Londonと重複あり）
    """
    hour = df.index.hour
    labels = pd.Series("Off", index=df.index)
    labels[(hour >= 0) & (hour < 8)] = "Tokyo"
    labels[(hour >= 8) & (hour < 13)] = "London"
    labels[(hour >= 13) & (hour < 16)] = "LondonNY"
    labels[(hour >= 16) & (hour < 22)] = "NewYork"
    return labels


def build_feature_matrix(
    df: pd.DataFrame,
    ofi_window: int = 100,
    vol_window: int = 500,
    mom_window: int = 200,
    reversal_ticks: int = 50,
) -> pd.DataFrame:
    """エッジ探索用の特徴量マトリクスを構築."""
    features = pd.DataFrame(index=df.index)
    features["spread"] = compute_spread(df)
    features["mid_price"] = compute_mid_price(df)
    features["mid_return"] = compute_mid_returns(df)
    features["tick_direction"] = compute_tick_direction(df)
    features["ofi"] = compute_order_flow_imbalance(df, window=ofi_window)
    features["volatility"] = compute_volatility(df, window=vol_window)
    features["momentum"] = compute_momentum(df, window=mom_window)
    features["reversal"] = compute_price_reversal(df, forward_ticks=reversal_ticks)
    features["session"] = compute_session_label(df)
    features["hour"] = df.index.hour
    features["weekday"] = df.index.dayofweek
    return features
