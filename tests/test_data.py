from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from ia_cnn import data
from ia_cnn.data import Pair, dataset, labels, load, output, read_npz, save


@pytest.mark.parametrize(
    "invalid",
    [
        [],
        [1.5],
        [-1],
        [10],
        [np.inf],
        [np.nan],
        [[1, 2]],
        ["1"],
        [[0] * 10],
        [[1] * 10],
        [[0.5] * 10],
    ],
)
def test_invalid_labels(invalid: object) -> None:
    with pytest.raises(ValueError):
        labels(np.asarray(invalid))


def test_scale_and_label_formats(samples: Pair) -> None:
    x, y = samples
    normalized, ids = dataset(x, y[:, None])
    assert normalized.dtype == np.float32
    np.testing.assert_allclose(normalized, x / 255)
    again, decoded = dataset(normalized, np.eye(10)[y])
    np.testing.assert_array_equal(again, normalized)
    np.testing.assert_array_equal(decoded, ids)
    np.testing.assert_array_equal(ids, y)


@pytest.mark.parametrize("invalid", [-0.01, 31, np.nan, np.inf])
def test_bad_pixels(invalid: float, samples: Pair) -> None:
    x, y = dataset(*samples)
    x[0, 0, 0, 0] = invalid
    with pytest.raises(ValueError):
        dataset(x, y)


def test_dimensions(samples: Pair) -> None:
    x, y = samples
    for invalid in (x[:2], x[..., 0], x.astype(np.int32)):
        with pytest.raises(ValueError):
            dataset(invalid, y)


def test_all_splits_roundtrip(tmp_path: Path, samples: Pair) -> None:
    file = tmp_path / "sub" / "数据.npz"
    save(file, train=samples, test=samples, val=samples)
    splits = load(file)
    assert set(splits) == {"train", "test", "val"}
    for x, y in splits.values():
        np.testing.assert_array_equal(x, samples[0].astype(np.float32) / 255)
        np.testing.assert_array_equal(y, samples[1])
    with pytest.raises(FileExistsError):
        save(file, train=samples)
    assert set(load(file)) == set(splits)


@pytest.mark.parametrize(
    ("a", "b", "name"),
    [
        ("X_train_subset", "y_train_subset", "train"),
        ("X_test", "y_test", "test"),
        ("x_train", "y_train", "train"),
        ("x", "y", "train"),
    ],
)
def test_legacy(tmp_path: Path, samples: Pair, a: str, b: str, name: str) -> None:
    file = tmp_path / "legacy.npz"
    x, y = samples
    np.savez_compressed(file, **{a: x, b: np.eye(10)[y]}, allow_pickle=False)
    np.testing.assert_array_equal(load(file)[name][1], y)


def test_invalid_archives(tmp_path: Path, samples: Pair) -> None:
    path = tmp_path / "bad.npz"
    x, y = samples
    with pytest.raises(ValueError):
        read_npz(path)
    path.write_bytes(b"not an archive")
    with pytest.raises(ValueError):
        read_npz(path)
    with ZipFile(path, "w") as archive:
        archive.writestr("file.txt", "hello")
    with pytest.raises(ValueError):
        read_npz(path)
    for payload in (
        {},
        {"x": x},
        {"x": x, "y": y, "x_train": x},
        {"y_test": y},
        {"other": y},
        {"x": x[:0], "y": y},
    ):
        np.savez(path, allow_pickle=False, **payload)
        with pytest.raises(ValueError):
            load(path)


def test_reject_object_arrays(tmp_path: Path) -> None:
    path = tmp_path / "objects.npz"
    np.savez(path, x=np.array(["example"], dtype=object))
    with pytest.raises(ValueError, match="numeric"):
        read_npz(path)


def test_archive_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "small.npz"
    np.savez_compressed(path, x=np.zeros(1024))
    monkeypatch.setattr(data, "MAX_BYTES", path.stat().st_size)
    with pytest.raises(ValueError, match="archive size"):
        read_npz(path)


def test_no_partial_results(tmp_path: Path) -> None:
    path = tmp_path / "output.npz"
    with pytest.raises(RuntimeError), output(path, ".npz") as temp:
        temp.write_bytes(b"partial")
        raise RuntimeError
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError), output(path, ".txt"):
        pytest.fail("unexpected output")


def test_never_replace(tmp_path: Path) -> None:
    path = tmp_path / "output.npz"
    with pytest.raises(FileExistsError), output(path, ".npz") as temp:
        temp.write_bytes(b"new")
        path.write_bytes(b"original")
    assert path.read_bytes() == b"original"
    alias = tmp_path / "alias.npz"
    alias.symlink_to(path)
    with pytest.raises(FileExistsError), output(alias, ".npz"):
        pytest.fail("unexpected output")


def test_output_limits(
    tmp_path: Path, samples: Pair, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = tmp_path / "alias"
    dest.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        save(dest / "dataset.npz", train=samples)
    with pytest.raises(ValueError):
        save(tmp_path / "empty.npz")
    monkeypatch.setattr(data, "MAX_BYTES", 10)
    with pytest.raises(ValueError, match="size"):
        save(tmp_path / "large.npz", train=samples)
    assert not (tmp_path / "large.npz").exists()


def test_extra_labels(tmp_path: Path, samples: Pair) -> None:
    x, y = samples
    file = tmp_path / "ambiguous.npz"
    np.savez(file, x=x, y=y, y_train=y)
    with pytest.raises(ValueError, match="extra"):
        load(file)
