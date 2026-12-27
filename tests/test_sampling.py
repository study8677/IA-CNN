import numpy as np
import pytest
from ia_cnn.data import Array, Pair, dataset
from ia_cnn.metrics import calculate_precision, report
from ia_cnn.sampling import augment, balance, cross_entropy, is_balanced, split, subset

rng = np.random.default_rng


def test_stratified_partition(samples: Pair) -> None:
    train, val = split(samples, 0.33, rng(7))
    for (x, y), n in [(train, 4), (val, 2)]:
        np.testing.assert_array_equal(np.bincount(y), [n] * 10)
        np.testing.assert_allclose(x[:, 0, 0, 0] * 255, y * 20)
    ids = np.concatenate([train[0], val[0]])[:, 0, 0, 1] * 255
    np.testing.assert_allclose(np.sort(ids), np.arange(60))
    np.testing.assert_array_equal(train[0], split(samples, 0.33, rng(7))[0][0])


@pytest.mark.parametrize("fraction", [0, 1, -1, float("nan")])
def test_bad_fraction(samples: Pair, fraction: float) -> None:
    with pytest.raises(ValueError):
        split(samples, fraction, rng())


def test_caps_and_sparse_classes(samples: Pair) -> None:
    x, y = samples
    sizes = (7,) * 9 + (1,)
    selected = subset(samples, sizes, rng(), cap=True)
    np.testing.assert_array_equal(np.bincount(selected[1]), [6] * 9 + [1])
    with pytest.raises(ValueError, match="two"):
        split(selected, 0.2, rng())
    with pytest.raises(ValueError, match="insufficient"):
        subset(samples, sizes, rng())
    with pytest.raises(ValueError, match="ten"):
        subset(samples, (1,), rng())
    with pytest.raises(ValueError, match="missing"):
        balance((x[:-6], y[:-6]), 10, rng())
    a, b = balance(selected, 3, rng(7))
    assert len(a) == 30 and is_balanced(b)
    assert not is_balanced(selected[1])
    assert is_balanced(np.eye(10)[b])


@pytest.mark.parametrize("legacy", [True, False])
def test_augmentation(samples: Pair, legacy: bool) -> None:
    x, _ = dataset(*samples)
    before = x.copy()
    result = augment(x[-1], rng(7), legacy=legacy)
    assert result.shape == (32, 32, 3) and result.dtype == np.float32
    assert 0 <= result.min() <= result.max() <= 1
    assert not np.array_equal(x[-1], result)
    np.testing.assert_array_equal(result, augment(x[-1], rng(7), legacy=legacy))
    np.testing.assert_array_equal(before, x)
    with pytest.raises(ValueError):
        augment(x[0, :1], rng())


def test_hard_examples_use_correct_class(
    samples: Pair, monkeypatch: pytest.MonkeyPatch
) -> None:
    x, y = samples
    p = np.eye(10)[y]
    hard = 6 * np.arange(10) + np.arange(10) % 6
    p[hard] = np.roll(p[hard], 1, axis=1)

    def identity(image: Array, *args: object, **kwargs: object) -> Array:
        return image

    monkeypatch.setattr("ia_cnn.sampling.augment", identity)
    result, ids = balance(samples, 9, rng(4), probs=p, top_k=1)
    for c in range(10):
        indices = np.rint(result[ids == c, 0, 0, 1] * 255).astype(int)
        np.testing.assert_array_equal(
            np.sort(indices), np.sort(np.r_[np.flatnonzero(y == c), [hard[c]] * 3])
        )
    with pytest.raises(ValueError):
        balance(samples, 4, rng(), probs=p[:-1])


@pytest.mark.parametrize(("n", "k"), [(0, 2), (10001, 1), (3, 0)])
def test_invalid_limits(n: int, k: int, samples: Pair) -> None:
    with pytest.raises(ValueError):
        balance(samples, n, rng(), top_k=k)


def test_entropy_and_smoothing() -> None:
    y = np.array([0, 1])
    p = np.array([[0.75, 0.25], [1.0, 0.0]])
    np.testing.assert_allclose(cross_entropy(y, p), -np.log([0.75, 1e-7]))
    assert cross_entropy(np.eye(2)[y], p, 0.2)[0] == pytest.approx(
        -0.9 * np.log(0.75) - 0.1 * np.log(0.25)
    )


@pytest.mark.parametrize(
    "p",
    [
        [1],
        [[1]],
        [[1, 1]],
        [[0, 0]],
        [[1.1, -0.1]],
        [[np.inf, 0]],
        [[np.nan, 1]],
        [[1, 0], [0, 1]],
    ],
)
def test_bad_predictions(p: object) -> None:
    with pytest.raises(ValueError):
        cross_entropy(np.array([0]), np.asarray(p))


def test_metrics_missing_classes() -> None:
    p = np.eye(10)[[0, 0, 1]]
    stats = report(np.array([0, 1, 1]), p)
    assert stats["accuracy"] == pytest.approx(2 / 3)
    assert stats["precision"] == [0.5, 1] + [0] * 8
    assert stats["recall"] == [1, 0.5] + [0] * 8
    assert stats["f1"][:2] == pytest.approx([2 / 3] * 2)
    assert stats["class_entropy"][2:] == [None] * 8
    for invalid in (np.ones((2, 1)), np.array([[-1]])):
        with pytest.raises(ValueError):
            calculate_precision(invalid)
    with pytest.raises(ValueError):
        report(np.array([1]), p)
