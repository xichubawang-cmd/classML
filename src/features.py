from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence
import warnings

import numpy as np
import pandas as pd

from log import log

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

EPS = 1e-9
META_COLS = ["symbol", "date", "interval"]
TARGET_COL = "fret12"


def safe_div(numerator: pd.Series | np.ndarray | float, denominator: pd.Series | np.ndarray | float) -> pd.Series | np.ndarray | float:
    return numerator / (denominator + EPS)


@dataclass
class FeatureEngineer:
    rolling_windows: Sequence[int]
    ewm_spans: Sequence[int]
    cross_section_cols: Sequence[str]
    passthrough_cols: Sequence[str] = ()
    skipped_features: list[str] = field(default_factory=list)

    def required_raw_columns(self) -> list[str]:
        base_cols = [
            "symbol",
            "interval",
            "fret12",
            "midpx",
            "lastpx",
            "open",
            "high",
            "low",
            "bid0",
            "ask0",
            "bid4",
            "ask4",
            "bid9",
            "ask9",
            "bid19",
            "ask19",
            "bsize0",
            "asize0",
            "bsize0_4",
            "asize0_4",
            "bsize5_9",
            "asize5_9",
            "btr0_4",
            "atr0_4",
            "nTradeBuy",
            "tradeBuyQty",
            "tradeBuyTurnover",
            "nTradeSell",
            "tradeSellQty",
            "tradeSellTurnover",
            "nAddBuy",
            "addBuyQty",
            "addBuyTurnover",
            "nAddSell",
            "addSellQty",
            "addSellTurnover",
            "nCxlBuy",
            "cxlBuyQty",
            "cxlBuyTurnover",
            "nCxlSell",
            "cxlSellQty",
            "cxlSellTurnover",
        ]
        ordered_cols = list(base_cols)
        for col in self.passthrough_cols:
            if col not in ordered_cols:
                ordered_cols.append(col)
        return ordered_cols

    def _add_if_possible(
        self,
        feature_map: dict[str, pd.Series],
        feature_cols: list[str],
        name: str,
        series: pd.Series | None,
    ) -> None:
        if series is None:
            self.skipped_features.append(name)
            log.yellow(f"Skip feature {name}: required columns missing")
            return
        feature_map[name] = series
        feature_cols.append(name)

    @staticmethod
    def _materialize_features(df: pd.DataFrame, feature_map: dict[str, pd.Series]) -> pd.DataFrame:
        missing_cols = [col for col in feature_map if col not in df.columns]
        if not missing_cols:
            return df
        return pd.concat([df, pd.DataFrame({col: feature_map[col] for col in missing_cols}, index=df.index)], axis=1)

    def _safe_group_shift(self, df: pd.DataFrame, group_keys: list[str], col: str, lag: int) -> pd.Series:
        return df.groupby(group_keys, sort=False)[col].shift(lag)

    def _safe_group_rolling(self, df: pd.DataFrame, group_keys: list[str], col: str, window: int, stat: str) -> pd.Series:
        group_obj = df.groupby(group_keys, sort=False)[col]
        if stat == "mean":
            return group_obj.transform(lambda s: s.rolling(window, min_periods=2).mean())
        if stat == "std":
            return group_obj.transform(lambda s: s.rolling(window, min_periods=2).std())
        if stat == "sum":
            return group_obj.transform(lambda s: s.rolling(window, min_periods=2).sum())
        raise ValueError(f"Unknown rolling stat: {stat}")

    def _safe_group_ewm(self, df: pd.DataFrame, group_keys: list[str], col: str, span: int) -> pd.Series:
        return df.groupby(group_keys, sort=False)[col].transform(
            lambda s: s.ewm(span=span, adjust=False, min_periods=2).mean()
        )

    def _cs_transform(self, df: pd.DataFrame, col: str, kind: str) -> pd.Series | None:
        if col not in df.columns:
            return None
        g = df.groupby(["date", "interval"], sort=False)[col]
        if kind == "rank":
            return g.transform(lambda s: s.rank(pct=True, method="average"))
        if kind == "zscore":
            return g.transform(lambda s: (s - s.mean()) / (s.std(ddof=0) + EPS))
        raise ValueError(f"Unknown cross section kind: {kind}")

    def transform(self, raw_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        df = raw_df.copy()
        if "date" not in df.columns:
            raise ValueError("Expected a date column before feature generation")
        df = df.sort_values(["symbol", "date", "interval"], kind="mergesort").reset_index(drop=True)
        group_keys = ["symbol", "date"]
        feature_map: dict[str, pd.Series] = {}
        feature_cols: list[str] = []

        # Base price / return features
        if "midpx" in df.columns:
            for lag in [1, 3, 6, 12, 24, 60]:
                shifted = self._safe_group_shift(df, group_keys, "midpx", lag)
                self._add_if_possible(feature_map, feature_cols, f"ret_{lag}", safe_div(df["midpx"] - shifted, shifted))
        else:
            self.skipped_features.append("ret_*")
            log.yellow("Skip price return features: midpx missing")

        if {"high", "low", "open", "lastpx", "midpx"}.issubset(df.columns):
            hl_range = safe_div(df["high"] - df["low"], df["midpx"])
            oc_return = safe_div(df["lastpx"] - df["open"], df["open"])
            close_to_high = safe_div(df["high"] - df["lastpx"], df["midpx"])
            close_to_low = safe_div(df["lastpx"] - df["low"], df["midpx"])
            self._add_if_possible(feature_map, feature_cols, "hl_range", hl_range)
            self._add_if_possible(feature_map, feature_cols, "oc_return", oc_return)
            self._add_if_possible(feature_map, feature_cols, "close_to_high", close_to_high)
            self._add_if_possible(feature_map, feature_cols, "close_to_low", close_to_low)
        else:
            self.skipped_features.append("hl_range/oc_return/close_to_high/close_to_low")
            log.yellow("Skip range features: high/low/open/lastpx/midpx missing")

        # Volatility features from ret_1
        df = self._materialize_features(df, feature_map)
        if "ret_1" in df.columns:
            for window in [6, 12, 24, 60]:
                vol_series = self._safe_group_rolling(df, group_keys, "ret_1", window, "std")
                self._add_if_possible(feature_map, feature_cols, f"vol_{window}", vol_series)
            df = self._materialize_features(df, feature_map)
            if "vol_12" in df.columns:
                self._add_if_possible(feature_map, feature_cols, "ret_12_over_vol_12", safe_div(df["ret_12"], df["vol_12"]))
            if "vol_24" in df.columns:
                self._add_if_possible(feature_map, feature_cols, "ret_24_over_vol_24", safe_div(df["ret_24"], df["vol_24"]))
        else:
            self.skipped_features.append("vol_*")
            log.yellow("Skip volatility features: ret_1 missing")

        # Book / spread features
        if {"ask0", "bid0", "bsize0", "asize0"}.issubset(df.columns):
            self._add_if_possible(feature_map, feature_cols, "spread", safe_div(df["ask0"] - df["bid0"], df["midpx"] if "midpx" in df.columns else 1.0))
            self._add_if_possible(feature_map, feature_cols, "imbalance_1", safe_div(df["bsize0"] - df["asize0"], df["bsize0"] + df["asize0"]))
        else:
            self.skipped_features.append("spread/imbalance_1")
            log.yellow("Skip spread/imbalance_1: ask0/bid0/bsize0/asize0 missing")

        if {"bsize0_4", "asize0_4", "btr0_4", "atr0_4"}.issubset(df.columns):
            self._add_if_possible(feature_map, feature_cols, "imbalance_5", safe_div(df["bsize0_4"] - df["asize0_4"], df["bsize0_4"] + df["asize0_4"]))
            self._add_if_possible(feature_map, feature_cols, "turnover_imbalance_5", safe_div(df["btr0_4"] - df["atr0_4"], df["btr0_4"] + df["atr0_4"]))
            self._add_if_possible(feature_map, feature_cols, "depth_5", df["bsize0_4"] + df["asize0_4"])
            self._add_if_possible(feature_map, feature_cols, "depth_money_5", df["btr0_4"] + df["atr0_4"])
        else:
            self.skipped_features.append("imbalance_5/turnover_imbalance_5/depth_5/depth_money_5")
            log.yellow("Skip 5-level book features: bsize0_4/asize0_4/btr0_4/atr0_4 missing")

        # Trade flow features
        if {"nTradeBuy", "nTradeSell"}.issubset(df.columns):
            self._add_if_possible(feature_map, feature_cols, "trade_count_imb", safe_div(df["nTradeBuy"] - df["nTradeSell"], df["nTradeBuy"] + df["nTradeSell"]))
        else:
            self.skipped_features.append("trade_count_imb")
            log.yellow("Skip trade_count_imb: nTradeBuy/nTradeSell missing")
        if {"tradeBuyQty", "tradeSellQty"}.issubset(df.columns):
            self._add_if_possible(feature_map, feature_cols, "trade_qty_imb", safe_div(df["tradeBuyQty"] - df["tradeSellQty"], df["tradeBuyQty"] + df["tradeSellQty"]))
            self._add_if_possible(feature_map, feature_cols, "trade_total_qty", df["tradeBuyQty"] + df["tradeSellQty"])
            self._add_if_possible(feature_map, feature_cols, "log_trade_qty", np.log1p(df["tradeBuyQty"] + df["tradeSellQty"]))
        else:
            self.skipped_features.append("trade_qty_imb/trade_total_qty/log_trade_qty")
            log.yellow("Skip trade qty features: tradeBuyQty/tradeSellQty missing")
        if {"tradeBuyTurnover", "tradeSellTurnover"}.issubset(df.columns):
            self._add_if_possible(feature_map, feature_cols, "trade_turnover_imb", safe_div(df["tradeBuyTurnover"] - df["tradeSellTurnover"], df["tradeBuyTurnover"] + df["tradeSellTurnover"]))
            self._add_if_possible(feature_map, feature_cols, "trade_total_turnover", df["tradeBuyTurnover"] + df["tradeSellTurnover"])
            self._add_if_possible(feature_map, feature_cols, "log_trade_turnover", np.log1p(df["tradeBuyTurnover"] + df["tradeSellTurnover"]))
        else:
            self.skipped_features.append("trade_turnover_imb/trade_total_turnover/log_trade_turnover")
            log.yellow("Skip trade turnover features: tradeBuyTurnover/tradeSellTurnover missing")

        # Add / cancel order flow features
        if {"nAddBuy", "nAddSell"}.issubset(df.columns):
            self._add_if_possible(feature_map, feature_cols, "add_count_imb", safe_div(df["nAddBuy"] - df["nAddSell"], df["nAddBuy"] + df["nAddSell"]))
        else:
            self.skipped_features.append("add_count_imb")
            log.yellow("Skip add_count_imb: nAddBuy/nAddSell missing")
        if {"addBuyQty", "addSellQty"}.issubset(df.columns):
            self._add_if_possible(feature_map, feature_cols, "add_qty_imb", safe_div(df["addBuyQty"] - df["addSellQty"], df["addBuyQty"] + df["addSellQty"]))
        else:
            self.skipped_features.append("add_qty_imb/net_buy_liquidity/net_sell_liquidity")
            log.yellow("Skip add qty features: addBuyQty/addSellQty missing")
        if {"addBuyTurnover", "addSellTurnover"}.issubset(df.columns):
            self._add_if_possible(feature_map, feature_cols, "add_turnover_imb", safe_div(df["addBuyTurnover"] - df["addSellTurnover"], df["addBuyTurnover"] + df["addSellTurnover"]))
        else:
            self.skipped_features.append("add_turnover_imb")
            log.yellow("Skip add_turnover_imb: addBuyTurnover/addSellTurnover missing")
        if {"nCxlBuy", "nCxlSell"}.issubset(df.columns):
            self._add_if_possible(feature_map, feature_cols, "cxl_count_imb", safe_div(df["nCxlSell"] - df["nCxlBuy"], df["nCxlSell"] + df["nCxlBuy"]))
        else:
            self.skipped_features.append("cxl_count_imb")
            log.yellow("Skip cxl_count_imb: nCxlBuy/nCxlSell missing")
        if {"cxlBuyQty", "cxlSellQty"}.issubset(df.columns):
            self._add_if_possible(feature_map, feature_cols, "cxl_qty_imb", safe_div(df["cxlSellQty"] - df["cxlBuyQty"], df["cxlSellQty"] + df["cxlBuyQty"]))
            self._add_if_possible(feature_map, feature_cols, "cxl_pressure_up", safe_div(df["cxlSellQty"] - df["cxlBuyQty"], df["cxlSellQty"] + df["cxlBuyQty"]))
        else:
            self.skipped_features.append("cxl_qty_imb/cxl_pressure_up")
            log.yellow("Skip cxl qty features: cxlBuyQty/cxlSellQty missing")
        if {"cxlBuyTurnover", "cxlSellTurnover"}.issubset(df.columns):
            self._add_if_possible(feature_map, feature_cols, "cxl_turnover_imb", safe_div(df["cxlSellTurnover"] - df["cxlBuyTurnover"], df["cxlSellTurnover"] + df["cxlBuyTurnover"]))
        else:
            self.skipped_features.append("cxl_turnover_imb")
            log.yellow("Skip cxl_turnover_imb: cxlBuyTurnover/cxlSellTurnover missing")
        if {"addBuyQty", "cxlBuyQty", "addSellQty", "cxlSellQty"}.issubset(df.columns):
            self._add_if_possible(feature_map, feature_cols, "net_buy_liquidity", df["addBuyQty"] - df["cxlBuyQty"])
            self._add_if_possible(feature_map, feature_cols, "net_sell_liquidity", df["addSellQty"] - df["cxlSellQty"])
            net_buy = df["addBuyQty"] - df["cxlBuyQty"]
            net_sell = df["addSellQty"] - df["cxlSellQty"]
            self._add_if_possible(feature_map, feature_cols, "net_liquidity_imb", safe_div(net_buy - net_sell, np.abs(net_buy) + np.abs(net_sell)))
            self._add_if_possible(
                feature_map,
                feature_cols,
                "upward_order_pressure",
                safe_div(
                    df["addBuyQty"] + df["cxlSellQty"] - df["addSellQty"] - df["cxlBuyQty"],
                    df["addBuyQty"] + df["cxlSellQty"] + df["addSellQty"] + df["cxlBuyQty"],
                ),
            )
        else:
            self.skipped_features.append("net_liquidity_imb/upward_order_pressure")
            log.yellow("Skip liquidity pressure features: add/cxl qty columns missing")

        df = self._materialize_features(df, feature_map)
        if "upward_order_pressure" in df.columns and "depth_5" in df.columns:
            self._add_if_possible(feature_map, feature_cols, "pressure_per_depth", safe_div(df["upward_order_pressure"], np.log1p(df["depth_5"])))
        else:
            self.skipped_features.append("pressure_per_depth")
            log.yellow("Skip pressure_per_depth: upward_order_pressure/depth_5 missing")

        # Rolling features
        df = self._materialize_features(df, feature_map)
        direction_pressure_cols = [
            "ret_1",
            "spread",
            "imbalance_5",
            "turnover_imbalance_5",
            "trade_qty_imb",
            "trade_turnover_imb",
            "add_qty_imb",
            "cxl_pressure_up",
            "upward_order_pressure",
        ]
        quantity_depth_cols = [
            "trade_total_qty",
            "trade_total_turnover",
            "log_trade_qty",
            "log_trade_turnover",
            "depth_5",
            "depth_money_5",
        ]
        rolling_sum_cols = ["trade_qty_imb", "trade_turnover_imb", "add_qty_imb", "upward_order_pressure"]
        for col in direction_pressure_cols:
            if col not in df.columns:
                log.yellow(f"Skip rolling for {col}: missing")
                continue
            for window in self.rolling_windows:
                self._add_if_possible(feature_map, feature_cols, f"{col}_roll{window}_mean", self._safe_group_rolling(df, group_keys, col, window, "mean"))
                self._add_if_possible(feature_map, feature_cols, f"{col}_roll{window}_std", self._safe_group_rolling(df, group_keys, col, window, "std"))
        for col in quantity_depth_cols:
            if col not in df.columns:
                log.yellow(f"Skip rolling for {col}: missing")
                continue
            for window in self.rolling_windows:
                self._add_if_possible(feature_map, feature_cols, f"{col}_roll{window}_mean", self._safe_group_rolling(df, group_keys, col, window, "mean"))
                self._add_if_possible(feature_map, feature_cols, f"{col}_roll{window}_std", self._safe_group_rolling(df, group_keys, col, window, "std"))
                self._add_if_possible(feature_map, feature_cols, f"{col}_roll{window}_sum", self._safe_group_rolling(df, group_keys, col, window, "sum"))
        for col in rolling_sum_cols:
            if col not in df.columns:
                continue
            for window in self.rolling_windows:
                self._add_if_possible(feature_map, feature_cols, f"{col}_roll{window}_sum", self._safe_group_rolling(df, group_keys, col, window, "sum"))

        # EWM features
        df = self._materialize_features(df, feature_map)
        ewm_cols = ["ret_1", "imbalance_5", "trade_qty_imb", "upward_order_pressure"]
        for col in ewm_cols:
            if col not in df.columns:
                log.yellow(f"Skip ewm for {col}: missing")
                continue
            for span in self.ewm_spans:
                self._add_if_possible(feature_map, feature_cols, f"{col}_ewm{span}", self._safe_group_ewm(df, group_keys, col, span))

        # Cross-section features
        df = self._materialize_features(df, feature_map)
        for col in self.cross_section_cols:
            rank_series = self._cs_transform(df, col, "rank")
            z_series = self._cs_transform(df, col, "zscore")
            if rank_series is not None:
                self._add_if_possible(feature_map, feature_cols, f"cs_rank_{col}", rank_series)
            if z_series is not None:
                self._add_if_possible(feature_map, feature_cols, f"cs_z_{col}", z_series)

        # Interaction features
        df = self._materialize_features(df, feature_map)
        interaction_pairs = [
            ("ret_12", "imbalance_5", "ret_12_x_imbalance_5"),
            ("ret_6", "imbalance_5", "ret_6_x_imbalance_5"),
            ("ret_12", "spread", "ret_12_x_spread"),
            ("ret_12", "depth_5", "ret_12_x_depth"),
            ("ret_12", "trade_qty_imb", "ret_12_x_trade_qty_imb"),
            ("ret_12", "upward_order_pressure", "ret_12_x_upward_order_pressure"),
        ]
        for left, right, name in interaction_pairs:
            if left in df.columns and right in df.columns:
                self._add_if_possible(feature_map, feature_cols, name, df[left] * df[right])
            else:
                log.yellow(f"Skip interaction {name}: missing {left} or {right}")
                self.skipped_features.append(name)

        if "pressure_per_depth" not in df.columns and {"upward_order_pressure", "depth_5"}.issubset(df.columns):
            self._add_if_possible(feature_map, feature_cols, "pressure_per_depth", safe_div(df["upward_order_pressure"], np.log1p(df["depth_5"])))

        # Final clean-up
        passthrough_df = pd.DataFrame(index=df.index)
        for col in self.passthrough_cols:
            if col in df.columns and col not in META_COLS and col != TARGET_COL and col not in feature_cols:
                passthrough_df[col] = df[col]
        meta_df = df[META_COLS + [TARGET_COL]].copy()
        feature_df = pd.DataFrame({col: feature_map[col] for col in feature_cols}, index=df.index)
        feature_df = feature_df.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)
        out = pd.concat([meta_df, passthrough_df, feature_df], axis=1)
        if TARGET_COL in out.columns:
            out[TARGET_COL] = pd.to_numeric(out[TARGET_COL], errors="coerce")
        out = out.dropna(subset=[TARGET_COL]).reset_index(drop=True)
        return out, feature_cols
