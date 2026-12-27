"""Validate numeric CIFAR arrays before passing them to sampling or training."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from os import link
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import IO, Any
from zipfile import BadZipFile, ZipFile
from zlib import error as DecompressionError

import numpy as np
from numpy.typing import NDArray

# Public NPY v1 readers are unannotated on older NumPy versions.
_read_magic: Callable[[IO[bytes]], tuple[int, int]] = np.lib.format.read_magic
_read_header: Callable[[IO[bytes]], tuple[tuple[int, ...], bool, np.dtype[Any]]] = (
    np.lib.format.read_array_header_1_0
)

Array = NDArray[Any]
Pair = tuple[Array, Array]
SHAPE = (32, 32, 3)
CLASSES = 10
MAX_ROWS = 100_000
MAX_BYTES = 1500 * 1024**2
KEYS = {
    "train": (
        ("x_train_lt", "y_train_lt"),
        ("x_train", "y_train"),
        ("X_train_subset", "y_train_subset"),
        ("x", "y"),
    ),
    "val": (("x_val", "y_val"),),
    "test": (("x_test", "y_test"), ("X_test", "y_test")),
}


def labels(y: Array, classes: int = CLASSES) -> Array:
    if y.dtype.kind not in "iuf" or not y.size or not np.isfinite(y).all():
        raise ValueError("expected finite numeric labels")
    if y.ndim == 2 and y.shape[1] == classes:
        if not (((y == 0) | (y == 1)).all() and (y.sum(axis=1) == 1).all()):
            raise ValueError("invalid one-hot labels")
        return np.asarray(y.argmax(axis=1), dtype=np.int64)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    if y.ndim != 1 or y.min() < 0 or y.max() >= classes or not (y == np.floor(y)).all():
        raise ValueError(f"expected integer labels in [0, {classes})")
    return y.astype(np.int64, copy=False)


def dataset(x: Array, y: Array) -> Pair:
    y = labels(y)
    if x.shape != (len(y), *SHAPE) or len(y) > MAX_ROWS:
        raise ValueError("expected matching (N,32,32,3) images and labels")
    if x.dtype == np.uint8:
        return x.astype(np.float32) / 255, y
    if x.dtype.kind != "f" or not (0 <= x.min() and x.max() <= 1):
        raise ValueError("use uint8 pixels or normalized floats in [0,1]")
    return x.astype(np.float32, copy=False), y


def check_archive(archive: ZipFile) -> None:
    """Bound both the ZIP payload and each declared NPY allocation."""
    entries = archive.infolist()
    if (
        not 1 <= len(entries) <= 32
        or len(set(archive.namelist())) != len(entries)
        or sum(e.file_size for e in entries) > MAX_BYTES
    ):
        raise ValueError("invalid archive size or duplicate members")
    for entry in entries:
        if not entry.filename.endswith(".npy") or entry.flag_bits & 1:
            raise ValueError("expected plain NPY members")
        with archive.open(entry) as stream:
            version = _read_magic(stream)
            if version != (1, 0):
                raise ValueError("expected NPY v1")
            shape, _, dtype = _read_header(stream)
            size = dtype.itemsize
            for n in shape:
                if not 0 < n <= MAX_ROWS * 10:
                    raise ValueError("invalid dimension")
                size *= n
            if (
                dtype.kind not in "iuf"
                or len(shape) > 4
                or size != entry.file_size - stream.tell()
            ):
                raise ValueError("invalid numeric array")


def read_npz(path: Path) -> dict[str, Array]:
    if (
        path.suffix.lower() != ".npz"
        or not path.is_file()
        or path.stat().st_size > MAX_BYTES
    ):
        raise ValueError(f"expected a local numeric .npz file: {path}")
    try:
        with path.open("rb") as file:
            with ZipFile(file) as archive:
                check_archive(archive)
            file.seek(0)
            with np.load(file, allow_pickle=False) as data:
                return {key: data[key] for key in data.files}
    except (BadZipFile, EOFError, NotImplementedError, DecompressionError) as exc:
        raise ValueError("invalid NPZ file") from exc


def load(path: Path) -> dict[str, Pair]:
    data = read_npz(path)
    splits = {}
    for name, keys in KEYS.items():
        matches = [(a, b) for a, b in keys if a in data]
        if not matches and not any(b in data for _, b in keys):
            continue
        if len(matches) != 1 or matches[0][1] not in data:
            raise ValueError(f"ambiguous or incomplete {name} split")
        a, b = matches[0]
        if any(key != b and key in data for _, key in keys):
            raise ValueError(f"extra labels for {name} split")
        splits[name] = dataset(data[a], data[b])
    if not splits:
        raise ValueError("no recognized image/label pairs")
    return splits


def validate_output(path: Path, suffix: str = ".npz") -> None:
    if not path.name.endswith(suffix):
        raise ValueError(f"expected output ending in {suffix}")
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"output already exists: {path}")
    if any(parent.is_symlink() for parent in path.parents):
        raise ValueError("output directory must not be a symlink")


@contextmanager
def output(path: Path, suffix: str) -> Iterator[Path]:
    """Publish a completed file in a caller-controlled directory, without replacing."""
    validate_output(path, suffix)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temp = Path(directory) / path.name
        yield temp
        if temp.stat().st_size > MAX_BYTES:
            raise ValueError("output exceeds archive size limit")
        link(temp, path)


def save(path: Path, *, layout: str = "x_train_lt", **splits: Pair) -> None:
    if not splits or layout not in dict(KEYS["train"]):
        raise ValueError("expected splits and a recognized output layout")
    payload = {}
    for name, pair in splits.items():
        a, b = KEYS[name][0]
        if name == "train":
            a, b = layout, dict(KEYS["train"])[layout]
        payload[a], payload[b] = dataset(*pair)
    with output(path, ".npz") as temp:
        np.savez(temp, allow_pickle=False, **payload)
