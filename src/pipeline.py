from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import time

try:
    import psutil
except Exception:  # pragma: no cover
    psutil = None

import numpy as np
import pandas as pd
from tradingcalendar import Calendar

from log import log

from .config import PipelineConfig, build_config
from .data import MarketDataLoader
from .evaluator import compute_metrics
from .features import FeatureEngineer, META_COLS, TARGET_COL
from .models import LightGBMRegressor, RidgeRegressor, blend_predictions


@dataclass
class SplitResult:
    name: str
    data: pd.DataFrame
    feature_cols: list[str]


class StageOnePipeline:
    def __init__(self, cfg: PipelineConfig | None = None):
        self.cfg = cfg or build_config()
        self.loader = MarketDataLoader(self.cfg.data_dir)
        self.calendar = Calendar()
        self.engineer = FeatureEngineer(
            rolling_windows=self.cfg.rolling_windows,
            ewm_spans=self.cfg.ewm_spans,
            cross_section_cols=self.cfg.cross_section_cols,
        )
        self.ridge = RidgeRegressor(alpha=self.cfg.ridge_alpha)
        self.lgbm = LightGBMRegressor(params=self.cfg.selected_lgbm_params())
        self.results: dict[str, dict[str, dict[str, float]]] = {}
        self.feature_importance: list[tuple[str, float]] = []
        self.run_stats: dict[str, object] = {}

    @staticmethod
    def _process_rss_mb() -> float | None:
        if psutil is None:
            return None
        return psutil.Process().memory_info().rss / (1024 * 1024)

    def _update_peak_rss(self) -> None:
        current = self._process_rss_mb()
        if current is None:
            return
        peak = self.run_stats.get("peak_rss_mb")
        if peak is None or current > peak:
            self.run_stats["peak_rss_mb"] = current

    def _dates(self, start: int, end: int) -> list[int]:
        dates = self.calendar.range(start, end)
        if not dates:
            raise ValueError(f"No trading days in range [{start}, {end}]")
        return list(dates)

    def _split_date_ranges(self) -> dict[str, tuple[int, int]]:
        if self.cfg.mode == "quick":
            return {
                "train": (self.cfg.quick_train_start, self.cfg.quick_train_end),
                "valid": (self.cfg.quick_valid_start, self.cfg.quick_valid_end),
                "test": (self.cfg.quick_test_start, self.cfg.quick_test_end),
            }
        if self.cfg.mode in {"lite", "full-lite"}:
            return {
                "train": (self.cfg.lite_train_start, self.cfg.lite_train_end),
                "valid": (self.cfg.lite_valid_start, self.cfg.lite_valid_end),
                "test": (self.cfg.lite_test_start, self.cfg.lite_test_end),
            }
        return {
            "train": (self.cfg.train_start, self.cfg.train_end),
            "valid": (self.cfg.valid_start, self.cfg.valid_end),
            "test": (self.cfg.test_start, self.cfg.test_end),
        }

    def _load_and_transform_days(self, dates: Iterable[int], split_name: str) -> SplitResult:
        split_start = time.perf_counter()
        raw_cols = self.engineer.required_raw_columns()
        frames: list[pd.DataFrame] = []
        feature_cols: list[str] = []
        seen: set[str] = set()
        skipped_before = len(self.engineer.skipped_features)

        for date in dates:
            day_df = self.loader.load_day(int(date), columns=raw_cols)
            feat_df, day_feature_cols = self.engineer.transform(day_df)
            frames.append(feat_df)
            for col in day_feature_cols:
                if col not in seen:
                    seen.add(col)
                    feature_cols.append(col)

        if not frames:
            raise ValueError("No feature frames were produced")

        data = pd.concat(frames, ignore_index=True)
        data = self._align_features(data, feature_cols)
        split_elapsed = time.perf_counter() - split_start
        self.run_stats[f"{split_name}_feature_seconds"] = split_elapsed
        self.run_stats[f"{split_name}_feature_rows"] = int(data.shape[0])
        self.run_stats[f"{split_name}_feature_cols"] = int(len(feature_cols))
        self.run_stats[f"{split_name}_rss_mb_after_features"] = self._process_rss_mb()
        self._update_peak_rss()
        skipped_after = len(self.engineer.skipped_features)
        if skipped_after > skipped_before:
            newly_skipped = self.engineer.skipped_features[skipped_before:skipped_after]
            if newly_skipped:
                log.yellow(f"Skipped feature groups: {newly_skipped}")
        return SplitResult(name="split", data=data, feature_cols=feature_cols)

    @staticmethod
    def _align_features(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
        out = df.copy()
        for col in feature_cols:
            if col not in out.columns:
                out[col] = 0.0
        out[feature_cols] = out[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)
        if TARGET_COL in out.columns:
            out[TARGET_COL] = pd.to_numeric(out[TARGET_COL], errors="coerce")
        out = out.dropna(subset=[TARGET_COL]).reset_index(drop=True)
        return out

    @staticmethod
    def _xy(df: pd.DataFrame, feature_cols: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
        x = df[feature_cols].copy()
        y = df[TARGET_COL].to_numpy(dtype=np.float32, copy=False)
        return x, y

    @staticmethod
    def _feature_table(feature_cols: list[str], importances: list[float]) -> list[tuple[str, float]]:
        pairs = list(zip(feature_cols, importances))
        return sorted(pairs, key=lambda item: item[1], reverse=True)

    def _fit_models(self, train_df: pd.DataFrame, feature_cols: list[str]) -> None:
        x_train, y_train = self._xy(train_df, feature_cols)
        self.ridge.fit(x_train, y_train, feature_names=feature_cols)
        self.lgbm.fit(x_train, y_train, feature_names=feature_cols)
        self.feature_importance = self.lgbm.feature_importance()
        self._update_peak_rss()

    def _evaluate_models(self, df: pd.DataFrame, feature_cols: list[str], split_name: str) -> dict[str, dict[str, float]]:
        x, y = self._xy(df, feature_cols)
        pred_ridge = self.ridge.predict(x)
        pred_lgbm = self.lgbm.predict(x)
        pred_ensemble = blend_predictions(pred_lgbm, pred_ridge, self.cfg.ensemble_weight_lgbm, self.cfg.ensemble_weight_ridge)
        metrics = {
            "ridge": compute_metrics(y, pred_ridge),
            "lgbm": compute_metrics(y, pred_lgbm),
            "ensemble": compute_metrics(y, pred_ensemble),
        }
        self.results[split_name] = metrics
        self._update_peak_rss()
        return metrics

    def _format_metrics(self, metrics: dict[str, dict[str, float]]) -> str:
        lines = ["| model | Pearson Corr | R2 | MSE |", "|---|---:|---:|---:|"]
        for model_name in ["ridge", "lgbm", "ensemble"]:
            item = metrics[model_name]
            lines.append(
                f"| {model_name} | {item['pearson']:.6f} | {item['r2']:.6f} | {item['mse']:.6f} |"
            )
        return "\n".join(lines)

    def _write_experiment_record(
        self,
        splits: dict[str, SplitResult],
        valid_metrics: dict[str, dict[str, float]],
        test_metrics: dict[str, dict[str, float]],
    ) -> None:
        self.cfg.experiment_path.parent.mkdir(parents=True, exist_ok=True)
        feature_importance_text = "\n".join(
            f"- {name}: {score:.6f}" for name, score in self.feature_importance[:30]
        ) or "- unavailable"
        skipped_unique = list(dict.fromkeys(self.engineer.skipped_features))
        skipped_text = "\n".join(f"- {item}" for item in skipped_unique[:50]) or "- none"
        split_ranges = self._split_date_ranges()
        content = f"""# Exp 001 - Core Feature Pipeline

## Run Summary
- run_mode: {self.cfg.mode}
- total_seconds: {self.run_stats.get('total_seconds', 'n/a')}
- peak_rss_mb: {self.run_stats.get('peak_rss_mb', 'n/a')}
- data_dir: {self.cfg.data_dir}

## Config
- ridge_alpha: {self.cfg.ridge_alpha}
- ensemble: 0.8 * LGBM + 0.2 * Ridge
- rolling_windows: {list(self.cfg.rolling_windows)}
- ewm_spans: {list(self.cfg.ewm_spans)}

## LGBM Params
```python
{self.cfg.selected_lgbm_params()}
```

## Time Split
- Train: {split_ranges['train'][0]} ~ {split_ranges['train'][1]}
- Valid: {split_ranges['valid'][0]} ~ {split_ranges['valid'][1]}
- Local Test: {split_ranges['test'][0]} ~ {split_ranges['test'][1]}

## Dates Used
- train_dates: {sorted(set(splits['train'].data['date'].unique().tolist()))[:5]} ... total={splits['train'].data['date'].nunique()}
- valid_dates: {sorted(set(splits['valid'].data['date'].unique().tolist()))[:5]} ... total={splits['valid'].data['date'].nunique()}
- test_dates: {sorted(set(splits['test'].data['date'].unique().tolist()))[:5]} ... total={splits['test'].data['date'].nunique()}

## Feature Count
- train feature columns: {len(splits['train'].feature_cols)}
- valid feature columns: {len(splits['valid'].feature_cols)}
- test feature columns: {len(splits['test'].feature_cols)}

## Split Runtime / Memory
- train_feature_seconds: {self.run_stats.get('train_feature_seconds', 'n/a')}
- valid_feature_seconds: {self.run_stats.get('valid_feature_seconds', 'n/a')}
- test_feature_seconds: {self.run_stats.get('test_feature_seconds', 'n/a')}
- train_rss_mb_after_features: {self.run_stats.get('train_rss_mb_after_features', 'n/a')}
- valid_rss_mb_after_features: {self.run_stats.get('valid_rss_mb_after_features', 'n/a')}
- test_rss_mb_after_features: {self.run_stats.get('test_rss_mb_after_features', 'n/a')}

## Valid Metrics
{self._format_metrics(valid_metrics)}

## Local Test Metrics
{self._format_metrics(test_metrics)}

## Top LightGBM Feature Importance
{feature_importance_text}

## Skipped Features / Missing Columns
{skipped_text}

## Notes
- `python meow.py` remains the entry point.
- shift / rolling / ewm use groupby(["symbol", "date"]).
- cross-sectional features use groupby(["date", "interval"]).
- feature columns exclude `symbol`, `date`, `interval`, `fret12`.
- valid and local test are both evaluated with models trained on the train split only.
""".strip()
        self.cfg.experiment_path.write_text(content, encoding="utf-8")
        log.inf(f"Wrote experiment record to {self.cfg.experiment_path}")

    def run(self) -> dict[str, dict[str, dict[str, float]]]:
        run_start = time.perf_counter()
        self.run_stats["rss_mb_start"] = self._process_rss_mb()
        self.run_stats["peak_rss_mb"] = self.run_stats["rss_mb_start"]
        split_ranges = self._split_date_ranges()
        split_dates = {
            split_name: self._dates(start, end)
            for split_name, (start, end) in split_ranges.items()
        }

        log.inf(f"Running stage-one pipeline in mode={self.cfg.mode}")
        train_split = self._load_and_transform_days(split_dates["train"], "train")
        valid_split = self._load_and_transform_days(split_dates["valid"], "valid")
        test_split = self._load_and_transform_days(split_dates["test"], "test")

        feature_cols = train_split.feature_cols
        train_df = train_split.data
        valid_df = self._align_features(valid_split.data, feature_cols)
        test_df = self._align_features(test_split.data, feature_cols)

        self._fit_models(train_df, feature_cols)
        valid_metrics = self._evaluate_models(valid_df, feature_cols, "valid")
        test_metrics = self._evaluate_models(test_df, feature_cols, "test")

        splits = {
            "train": train_split,
            "valid": valid_split,
            "test": test_split,
        }
        self.run_stats["total_seconds"] = time.perf_counter() - run_start
        self.run_stats["rss_mb_end"] = self._process_rss_mb()
        self._update_peak_rss()
        self._write_experiment_record(splits, valid_metrics, test_metrics)
        return self.results


def main() -> dict[str, dict[str, dict[str, float]]]:
    pipeline = StageOnePipeline()
    results = pipeline.run()
    for split_name, metrics in results.items():
        log.inf(f"{split_name} -> {metrics}")
    return results
