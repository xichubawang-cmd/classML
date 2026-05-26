from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd

from log import log
from tradingcalendar import Calendar


class MarketDataLoader:
    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)
        self.calendar = Calendar()

    def available_dates(self) -> list[int]:
        dates: list[int] = []
        for path in sorted(self.data_dir.glob("*.h5")):
            try:
                dates.append(int(path.stem))
            except ValueError:
                continue
        return dates

    def load_day(self, date: int, columns: Sequence[str] | None = None) -> pd.DataFrame:
        path = self.data_dir / f"{date}.h5"
        if not path.exists():
            raise FileNotFoundError(f"Missing data file: {path}")
        df = pd.read_hdf(path, key="h5")
        if columns is not None:
            available_columns = [col for col in columns if col in df.columns]
            df = df[available_columns].copy()
        df = df.copy()
        df["date"] = int(date)
        return df

    def load_dates(self, dates: Iterable[int], columns: Sequence[str] | None = None) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        for date in dates:
            try:
                frames.append(self.load_day(int(date), columns=columns))
            except FileNotFoundError as exc:
                log.yellow(str(exc))
        if not frames:
            raise ValueError("No data loaded for the requested dates")
        return pd.concat(frames, ignore_index=True)
