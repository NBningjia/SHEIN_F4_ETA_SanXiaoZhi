"""Chronological windows and parcel features available at warehouse entry."""

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from utils.config import DAY, ROW_COUNTS, WINDOWS


ORIGIN = np.datetime64("2026-08-01", "s")


@dataclass(frozen=True)
class Fold:
    fit: np.ndarray
    query: np.ndarray
    calibration: np.ndarray
    cutoff: int
    observed: int


def log(*parts):
    print(datetime.now().strftime("%H:%M:%S"), *parts, flush=True)


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = None
    try:
        with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as stream:
            pending = Path(stream.name)
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        pending.replace(path)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def seconds(date):
    return int((np.datetime64(date, "s") - ORIGIN) / np.timedelta64(1, "s"))


def holdout_pool(size):
    draws = np.random.default_rng(20261116).random(size)
    return (draws >= .65) & (draws < .91)


def fold_rows(train, test, name, holdout):
    start, end = map(seconds, WINDOWS[name])
    official = name == "official"
    observed = int(train["sign_time"].max()) + 1 if official else start
    pay, issue, sign = (train[key] for key in ("pay_time", "issue_time", "sign_time"))
    fit = np.flatnonzero((pay < start) & (issue < observed) & (sign < observed))
    if official and len(fit) != ROW_COUNTS["train"]:
        raise ValueError("The official model must use every training label")
    query_pay = test["pay_time"] if official else pay
    query = np.flatnonzero((query_pay >= start) & (query_pay < end))
    if official and len(query) != ROW_COUNTS["test"]:
        raise ValueError("Every test parcel must be in the official payment window")
    calibration = np.flatnonzero(holdout & (pay >= start - 32 * DAY)
                                 & (pay < start - 11 * DAY) & (issue < start))
    if not (len(fit) and len(query) and len(calibration)):
        raise ValueError(f"Empty fitting, prediction or calibration pool in {name}")
    return Fold(fit, query, calibration, start, observed)


def wait_hours(data, rows):
    return (data["issue_time"][rows] - data["pay_time"][rows]).astype("float32") / 3600


def time_features(data, rows):
    pay, issue = data["pay_time"][rows], data["issue_time"][rows]
    weight, goods = data["weight"][rows], data["goods"][rows]
    waiting = wait_hours(data, rows)
    pay_week = (pay // DAY + 5) % 7
    issue_week = (issue // DAY + 5) % 7
    pay_clock, issue_clock = pay % DAY / DAY, issue % DAY / DAY
    phase = [pay_week / 7, issue_week / 7, pay_clock, issue_clock]
    return np.column_stack([
        np.log1p(np.minimum(weight, 30_000)) / 8, weight > 30_000,
        np.log1p(np.minimum(goods, 100)) / 3, goods > 100,
        np.log1p(np.minimum(weight, 30_000) / np.minimum(goods, 100)) / 7,
        np.log1p(waiting) / 4, waiting / 96,
        pay_week / 6, issue_week / 6, pay_clock, issue_clock,
        *[fn(2 * np.pi * v) for v in phase for fn in (np.sin, np.cos)],
    ]).astype("float32")
