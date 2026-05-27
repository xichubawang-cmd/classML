from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
import pandas as pd

from log import log

from .config import build_config
from .features import TARGET_COL


CORE_FEATURES: dict[str, list[str]] = {
    "order_flow": [
        "add_count_imb",
        "add_qty_imb",
        "add_turnover_imb",
        "cxl_count_imb",
        "cxl_qty_imb",
        "cxl_turnover_imb",
        "cxl_pressure_up",
        "net_liquidity_imb",
        "upward_order_pressure",
        "pressure_per_depth",
    ],
    "trade": [
        "trade_count_imb",
        "trade_qty_imb",
        "trade_turnover_imb",
        "trade_total_qty",
        "trade_total_turnover",
        "log_trade_qty",
        "log_trade_turnover",
    ],
    "rolling_ewm_repr": [
        "ret_1_roll24_mean",
        "spread_roll24_std",
        "spread_roll24_mean",
        "imbalance_5_ewm24",
        "upward_order_pressure_ewm24",
        "vol_60",
        "vol_24",
    ],
}


@dataclass
class Stage2CoreIcirRunner:
    mode: str | None = None

    def __post_init__(self) -> None:
        self.cfg = build_config(self.mode)
        self.repo_root = self.cfg.docs_path.parent
        self.cache_dir = self.cfg.feature_cache_dir / "stage2a" / self.cfg.mode
        self.output_dir = self.repo_root / "outputs"
        self.experiment_path = self.repo_root / "experiments" / "exp002b_core_icir.md"
        self.feature_cols_path = self.cache_dir / "feature_cols.json"

    def _load_cached_split(self, name: str) -> pd.DataFrame | None:
        path = self.cache_dir / f"{name}.pkl"
        if not path.exists():
            log.red(f"Missing cache file: {path}")
            return None
        try:
            return pd.read_pickle(path)
        except Exception as exc:
            log.red(f"Failed to load cache file {path}: {exc}")
            return None

    def _load_feature_cols(self) -> list[str] | None:
        if not self.feature_cols_path.exists():
            log.red(f"Missing cache file: {self.feature_cols_path}")
            return None
        try:
            return json.loads(self.feature_cols_path.read_text(encoding="utf-8"))
        except Exception as exc:
            log.red(f"Failed to load cache file {self.feature_cols_path}: {exc}")
            return None

    @staticmethod
    def _daily_ic_by_feature(df: pd.DataFrame, feature: str, target_col: str) -> list[float]:
        daily_ics: list[float] = []
        for _, group in df.groupby("date", sort=False):
            if feature not in group.columns or target_col not in group.columns:
                continue
            subset = group[[feature, target_col]].replace([np.inf, -np.inf], np.nan).dropna()
            if subset.shape[0] < 3:
                continue
            x = subset[feature].to_numpy(dtype=float, copy=False)
            y = subset[target_col].to_numpy(dtype=float, copy=False)
            if np.std(x) == 0.0 or np.std(y) == 0.0:
                continue
            corr = float(np.corrcoef(x, y)[0, 1])
            if np.isfinite(corr):
                daily_ics.append(corr)
        return daily_ics

    @staticmethod
    def _summarize_ic(daily_ics: list[float]) -> dict[str, float]:
        if not daily_ics:
            return {
                "mean_ic": float("nan"),
                "std_ic": float("nan"),
                "icir": float("nan"),
                "positive_rate": float("nan"),
                "num_days": 0.0,
                "abs_mean_ic": float("nan"),
            }
        arr = np.asarray(daily_ics, dtype=float)
        mean_ic = float(np.mean(arr))
        std_ic = float(np.std(arr, ddof=0))
        icir = float(mean_ic / (std_ic + 1e-12))
        positive_rate = float(np.mean(arr > 0.0))
        num_days = float(arr.size)
        return {
            "mean_ic": mean_ic,
            "std_ic": std_ic,
            "icir": icir,
            "positive_rate": positive_rate,
            "num_days": num_days,
            "abs_mean_ic": float(abs(mean_ic)),
        }

    def _compute_for_split(self, split_name: str, df: pd.DataFrame) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        if TARGET_COL not in df.columns:
            log.red(f"Missing target column in {split_name}: {TARGET_COL}")
            return rows
        for feature in self._core_feature_list():
            if feature not in df.columns:
                rows.append(
                    {
                        "split": split_name,
                        "feature": feature,
                        "mean_ic": float("nan"),
                        "std_ic": float("nan"),
                        "icir": float("nan"),
                        "positive_rate": float("nan"),
                        "num_days": 0,
                        "abs_mean_ic": float("nan"),
                        "skipped_reason": "missing_feature",
                    }
                )
                continue
            daily_ics = self._daily_ic_by_feature(df, feature, TARGET_COL)
            summary = self._summarize_ic(daily_ics)
            skipped_reason = ""
            if summary["num_days"] == 0:
                skipped_reason = "insufficient_valid_days"
            rows.append(
                {
                    "split": split_name,
                    "feature": feature,
                    "mean_ic": summary["mean_ic"],
                    "std_ic": summary["std_ic"],
                    "icir": summary["icir"],
                    "positive_rate": summary["positive_rate"],
                    "num_days": int(summary["num_days"]),
                    "abs_mean_ic": summary["abs_mean_ic"],
                    "skipped_reason": skipped_reason,
                }
            )
        return rows

    def _core_feature_list(self) -> list[str]:
        features: list[str] = []
        for items in CORE_FEATURES.values():
            for name in items:
                if name not in features:
                    features.append(name)
        return features

    @staticmethod
    def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.sort_values(["split", "abs_mean_ic"], ascending=[True, False])
        df.to_csv(path, index=False, float_format="%.10f")

    def _write_markdown_report(self, rows: list[dict[str, object]]) -> None:
        df = pd.DataFrame(rows)
        if df.empty:
            content = "# Exp 002B - Core Feature IC/ICIR\n\nNo results were produced."
            self.experiment_path.write_text(content, encoding="utf-8")
            return

        def top_by_group(split_name: str, group_name: str, top_n: int = 5) -> list[dict[str, object]]:
            subset = df[(df["split"] == split_name) & (df["feature"].isin(CORE_FEATURES[group_name]))]
            subset = subset[subset["abs_mean_ic"].notna()]
            subset = subset.sort_values("abs_mean_ic", ascending=False).head(top_n)
            return subset.to_dict("records")

        def format_rows(items: list[dict[str, object]]) -> str:
            if not items:
                return "- none"
            lines = []
            for item in items:
                lines.append(
                    f"- {item['feature']}: mean_ic={item['mean_ic']:.6f}, icir={item['icir']:.3f}, num_days={item['num_days']}"
                )
            return "\n".join(lines)

        split_names = ["valid", "test", "valid_test"]
        sections: list[str] = []
        for split_name in split_names:
            sections.append(f"### {split_name}")
            for group_name in CORE_FEATURES:
                items = top_by_group(split_name, group_name)
                sections.append(f"- {group_name} top features:\n{format_rows(items)}")

        missing = df[df["skipped_reason"] != ""]
        missing_lines = "- none"
        if not missing.empty:
            missing_lines = "\n".join(
                f"- {row['split']}:{row['feature']} -> {row['skipped_reason']}"
                for _, row in missing.iterrows()
            )

        content = "\n".join(
            [
                "# Exp 002B - Core Feature IC/ICIR",
                "",
                "## Purpose",
                "Lightweight IC/ICIR check before Stage 2B. This uses Stage 2A cache and does not retrain models.",
                "",
                "## Data Source",
                f"- cache_dir: {self.cache_dir}",
                "- cache files: valid.pkl, test.pkl, feature_cols.json",
                "",
                "## Feature Scope",
                "- order_flow, trade, rolling_ewm_repr",
                "",
                "## Summary",
                *sections,
                "",
                "## Skipped Features",
                missing_lines,
                "",
                "## Notes",
                "If cache files are missing, run MEOW_STAGE=stage2a to build cache before running this check.",
            ]
        )
        self.experiment_path.write_text(content, encoding="utf-8")
        log.inf(f"Wrote IC/ICIR report to {self.experiment_path}")

    def run(self) -> None:
        valid_df = self._load_cached_split("valid")
        test_df = self._load_cached_split("test")
        if valid_df is None or test_df is None:
            log.red("Stage2 cache not found. Run MEOW_STAGE=stage2a to build cache first.")
            return

        feature_cols = self._load_feature_cols()
        if not feature_cols:
            log.red("Stage2 cache feature_cols.json missing or invalid. Run MEOW_STAGE=stage2a to build cache first.")
            return

        valid_test_df = pd.concat([valid_df, test_df], ignore_index=True)
        rows: list[dict[str, object]] = []
        rows.extend(self._compute_for_split("valid", valid_df))
        rows.extend(self._compute_for_split("test", test_df))
        rows.extend(self._compute_for_split("valid_test", valid_test_df))

        output_path = self.output_dir / "feature_icir_core.csv"
        self._write_csv(output_path, rows)
        self._write_markdown_report(rows)


def main() -> None:
    runner = Stage2CoreIcirRunner()
    runner.run()


if __name__ == "__main__":
    main()
