"""Build a row-aligned NumPy cache directly from the two official CSVs."""

from errno import EEXIST, ENOTEMPTY
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

from utils.config import CATEGORIES, DATA_FILES, ROW_COUNTS
from utils.data import ORIGIN, log


BLOCK_SIZE = 160_000
DTYPES = {
    "pkg": "S16", "cat": "int32", "weight": "float32", "goods": "float32",
    "pay_time": "int32", "issue_time": "int32", "sign_time": "int32", "y": "float64",
}


def file_digest(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def timestamp(series):
    parsed = pd.to_datetime(series, format="%Y-%m-%d %H:%M:%S", cache=False)
    if parsed.isna().any():
        raise ValueError(f"Missing timestamp in {series.name}")
    values = parsed.to_numpy(dtype="datetime64[s]")
    return (values - ORIGIN).astype("int32")


def category(series):
    # Nonempty anonymous codes use a single prefix for each field in the official schema.
    rows, labels = pd.factorize(series, sort=False)
    parts = pd.Series(labels).str.rsplit("_", n=1)
    if parts.str[0][labels != ""].nunique() > 1:
        raise ValueError(f"Multiple category prefixes in {series.name}")
    values = pd.to_numeric(parts.str[-1].replace("", "0")).to_numpy(dtype="int64")
    if (values < 0).any() or (values >= np.iinfo(np.int16).max).any():
        raise ValueError(f"Category index outside the supported range in {series.name}")
    return values.astype("int32")[rows]


def fields(is_train):
    return DTYPES if is_train else {key: dtype for key, dtype in DTYPES.items() if key not in {"sign_time", "y"}}


def extract(path, split, directory):
    is_train = split == "train"
    size = ROW_COUNTS[split]
    timestamps = ["pay_time", "issue_time"] + (["sign_time"] if is_train else [])
    columns = ["pkg_no", "weight", "pkg_goods_cnt", *CATEGORIES, *timestamps]
    if is_train:
        columns.append("y_total_hours")
    mapped = {
        key: np.lib.format.open_memmap(directory / f"{key}.npy", mode="w+", dtype=dtype,
                                      shape=(size, len(CATEGORIES)) if key == "cat" else (size,))
        for key, dtype in fields(is_train).items()
    }
    start = perf_counter()
    pos = 0
    for chunk in pd.read_csv(path, usecols=columns, dtype=str, keep_default_na=False,
                             encoding="utf-8-sig", chunksize=BLOCK_SIZE):
        stop = pos + len(chunk)
        if stop > size:
            raise ValueError(f"{path.name} has more than {size:,} rows")
        key_length = chunk["pkg_no"].str.len()
        if not key_length.between(1, 16).all():
            raise ValueError(f"Invalid pkg_no in {path.name} at rows {pos + 1}–{stop}")
        values = {key: timestamp(chunk[key]) for key in timestamps}
        values["pkg"] = chunk["pkg_no"].to_numpy(dtype="S16")
        values["weight"] = pd.to_numeric(chunk["weight"]).to_numpy(dtype="float32")
        values["goods"] = pd.to_numeric(chunk["pkg_goods_cnt"]).to_numpy(dtype="float32")
        values["cat"] = np.column_stack([category(chunk[key]) for key in CATEGORIES])
        if (values["issue_time"] < values["pay_time"]).any():
            raise ValueError(f"Warehouse entry precedes payment in {path.name}")
        if is_train:
            values["y"] = pd.to_numeric(chunk["y_total_hours"]).to_numpy(dtype="float64")
            if ((values["sign_time"] < values["issue_time"]).any()
                    or not (np.isfinite(values["y"]) & (values["y"] > 0) & (values["y"] < 2160)).all()):
                raise ValueError(f"Invalid signing time or delivery label in {path.name}")
        for key, array in values.items():
            mapped[key][pos:stop] = array
        pos = stop
        if pos % 800_000 == 0:
            log(path.name, f"{pos:,}/{size:,}", f"{perf_counter() - start:.1f}s")
    if pos != size:
        raise ValueError(f"{path.name} has {pos:,} rows, expected {size:,}")
    if len(np.unique(mapped["pkg"])) != size:
        raise ValueError(f"Duplicate pkg_no in {path.name}")
    for array in mapped.values():
        array.flush()
    log(path.name, f"prepared {pos:,} rows in {perf_counter() - start:.1f}s")


def load_split(data_dir, cache_dir, split, expected_digest=None):
    source = data_dir / DATA_FILES[split]
    if not source.is_file():
        raise FileNotFoundError(f"Missing official CSV: {source}")
    before = source.stat()
    digest = file_digest(source)
    if expected_digest is not None and expected_digest != digest:
        raise ValueError(f"{source.name} differs from the data used for the original checkpoints")
    directory = cache_dir / f"{split}-{digest}"
    if not directory.is_dir():
        cache_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache_dir) as temporary:
            pending = Path(temporary) / split
            pending.mkdir()
            extract(source, split, pending)
            after = source.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise ValueError(f"{source.name} changed during preparation")
            try:
                pending.rename(directory)
            except OSError as exc:
                if exc.errno not in {EEXIST, ENOTEMPTY} or not directory.is_dir():
                    raise
    data = {
        key: np.load(directory / f"{key}.npy", mmap_mode="r")
        for key in fields(split == "train")
    }
    return data, digest
