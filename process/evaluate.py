"""Score complete labelled windows and export the competition CSV."""

import csv
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np

from utils.calibration import calibrate, raw_promise
from utils.data import wait_hours
from utils.network import PROBS, Q50, Q90, Q97


def outcomes(y, hours):
    result = {"rows": len(hours), "promise_mean_hours": float(hours.mean()) if len(hours) else None}
    if len(hours) and y is not None:
        result.update(on_time=float(np.mean(y <= hours)), severe_late=float(np.mean(y - hours > 24)))
    return result


def score(carrier, y, hours):
    by_carrier = {f"LSP_{key:04d}": outcomes(y[carrier == key], hours[carrier == key])
                  for key in np.unique(carrier)}
    me = abs(float(hours.mean()) - float(y.mean()))
    on_time = np.array([row["on_time"] for row in by_carrier.values()])
    severe = np.array([row["severe_late"] for row in by_carrier.values()])
    pen_on = float(5 * np.maximum(0., (.90 - on_time) * 100).sum())
    pen_severe = float(5 * np.maximum(0., (severe - .03) * 100).sum())
    return {
        "ME": me, "pen_ontime": pen_on, "pen_severe": pen_severe,
        "B": me + pen_on, "A": me + pen_on + pen_severe,
    }, by_carrier


def distribution_metrics(y, quantiles):
    losses = []
    for prediction, probability in zip(quantiles.T, PROBS, strict=True):
        residual = y - prediction
        loss = np.mean(np.maximum(probability * residual, (probability - 1) * residual))
        losses.append(float(loss))
    return {
        "p50_mae": 2 * losses[Q50],
        "p90_pinball": losses[Q90],
        "p97_pinball": losses[Q97],
        "distribution_error": float(2 * np.trapezoid(losses, x=PROBS)),
    }


def write_predictions(path, keys, hours, elapsed, source=None):
    if len(keys) != len(hours) or not (np.isfinite(hours) & (hours > 0) & (hours >= elapsed)).all():
        raise ValueError("Predictions must be complete, finite, positive, and cover elapsed time")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", newline="", delete=False) as stream:
        pending = Path(stream.name)
    try:
        with pending.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("pkg_no", "pred_hours"))
            writer.writerows((key.decode("ascii"), f"{t:.8f}") for key, t in zip(keys, hours, strict=True))
        if source is not None:
            verify_predictions(pending, source, hours)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def verify_predictions(prediction, source, hours):
    with prediction.open(encoding="utf-8", newline="") as generated, source.open(
        encoding="utf-8-sig", newline=""
    ) as official:
        pred, raw = csv.reader(generated), csv.reader(official)
        if next(pred) != ["pkg_no", "pred_hours"] or next(raw)[0] != "pkg_no":
            raise ValueError("Invalid submission or source header")
        for line, (row, parcel, expected) in enumerate(zip(pred, raw, hours, strict=True), start=2):
            key, value = row
            if key != parcel[0] or value != f"{expected:.8f}" or float(value) <= 0:
                raise ValueError(f"Submission row {line} does not match the official test CSV")


def write_truth(path, keys, carrier, y):
    with TemporaryDirectory(dir=path.parent) as temporary:
        pending = Path(temporary) / path.name
        with pending.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("pkg_no", "lgs_company_nm", "y_total_hours"))
            writer.writerows((key.decode("ascii"), f"LSP_{g:04d}", float(value))
                             for key, g, value in zip(keys, carrier, y, strict=True))
        pending.replace(path)


def evaluate(name, train, future, fold, quantiles, cal_quantiles, output, test_csv):
    rows = fold.query
    categories = future["cat"][rows]
    elapsed = wait_hours(future, rows)
    raw = raw_promise(quantiles)
    hours, groups, calibration = calibrate(train, fold, categories, elapsed, raw, cal_quantiles)
    official = name == "official"
    y = None if official else future["y"][rows]
    result = {
        "fit_rows": len(fold.fit),
        "query_rows": len(rows),
        "calibration_rows": len(fold.calibration),
        "promise_mean_hours": float(hours.mean()),
        "promise_min_hours": float(hours.min()),
        "promise_max_hours": float(hours.max()),
        "calibration": calibration,
        "by_slice": {key: outcomes(None if official else y[mask], hours[mask]) for key, mask in groups.items()},
    }
    keys = future["pkg"][rows]
    if official:
        write_predictions(output / "submission.csv", keys, hours, elapsed, test_csv)
    else:
        result["scores"], result["carriers"] = score(categories[:, 0], y, hours)
        result["raw_scores"] = score(categories[:, 0], y, raw)[0]
        result["distribution"] = distribution_metrics(y, quantiles)
        directory = output / name
        write_predictions(directory / "prediction.csv", keys, hours, elapsed)
        write_truth(directory / "truth.csv", keys, categories[:, 0], y)
    return result
