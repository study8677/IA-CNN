"""CIFAR long-tail subsets, class-wise hard examples and bounded augmentation."""

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from .data import CLASSES, MAX_ROWS, SHAPE, Array, Pair, dataset, labels

LONG_TAIL = (8000,) * 5 + (200, 100, 50, 20, 10)
RNG = np.random.Generator


def groups(y: Array) -> list[Array]:
    result = [np.flatnonzero(y == i) for i in range(CLASSES)]
    missing = [i for i, indices in enumerate(result) if not indices.size]
    if missing:
        raise ValueError(f"missing classes: {missing}")
    return result


def subset(pair: Pair, sizes: tuple[int, ...], rng: RNG, *, cap: bool = False) -> Pair:
    x, y = dataset(*pair)
    if len(sizes) != CLASSES or any(type(n) is not int or n < 1 for n in sizes):
        raise ValueError("provide ten positive class sizes")
    chosen = []
    for indices, n in zip(groups(y), sizes, strict=True):
        if not cap and n > len(indices):
            raise ValueError("insufficient samples for subset")
        chosen.append(rng.permutation(indices)[:n])
    order = rng.permutation(np.concatenate(chosen))
    return x[order], y[order]


def split(pair: Pair, fraction: float, rng: RNG) -> tuple[Pair, Pair]:
    x, y = dataset(*pair)
    if not 0 < fraction < 1:
        raise ValueError("validation fraction must be in (0,1)")
    train: list[int] = []
    val: list[int] = []
    for indices in groups(y):
        if len(indices) < 2:
            raise ValueError("need at least two examples per class to split")
        indices = rng.permutation(indices)
        n = max(1, min(len(indices) - 1, round(len(indices) * fraction)))
        train.extend(indices[n:])
        val.extend(indices[:n])
    a, b = rng.permutation(train), rng.permutation(val)
    return (x[a], y[a]), (x[b], y[b])


def cross_entropy(y: Array, probs: Array, smoothing: float = 0) -> Array:
    if probs.ndim != 2 or probs.shape[1] < 2 or probs.dtype.kind not in "fiu":
        raise ValueError("expected probability matrix")
    y = labels(y, probs.shape[1])
    p = probs.astype(np.float64)
    if (
        len(y) != len(p)
        or not 0 <= smoothing <= 1
        or not np.isfinite(p).all()
        or (p < 0).any()
        or (p > 1).any()
        or not np.allclose(p.sum(axis=1), 1, atol=1e-6)
    ):
        raise ValueError("invalid probability distribution or smoothing")
    losses = -np.log(np.maximum(p, 1e-7))
    hard = losses[np.arange(len(y)), y]
    return np.asarray((1 - smoothing) * hard + smoothing * losses.mean(axis=1))


def is_balanced(y: Array) -> bool:
    count = y.shape[1] if y.ndim == 2 and y.shape[1] > 1 else CLASSES
    return bool(np.ptp(np.bincount(labels(y, count), minlength=count)) <= 1)


def augment(image: Array, rng: RNG, *, legacy: bool = False) -> Array:
    """Transform a normalized RGB image. Keep all color changes in one scale."""
    if (
        image.shape != SHAPE
        or image.dtype.kind != "f"
        or not (0 <= image.min() and image.max() <= 1)
    ):
        raise ValueError("expected normalized CIFAR image")
    if legacy:
        flip = int(rng.integers(-1, 2))
        image = np.flip(image, axis=(0, 1) if flip == -1 else flip)
        pil = Image.fromarray(np.rint(image * 255).astype(np.uint8))
        pil = pil.rotate(int(rng.integers(-10, 10)), Image.Resampling.BILINEAR)
        pil = pil.filter(ImageFilter.GaussianBlur(0.5))
        bright = np.asarray(pil, dtype=np.float32) * 1.2 + 30
        return np.asarray(np.clip(bright, 0, 255) / 255, dtype=np.float32)
    image = np.rot90(image, int(rng.integers(4)))
    for axis in (0, 1):
        if rng.random() < 0.5:
            image = np.flip(image, axis)
    pixels = np.clip(image + rng.uniform(-0.1, 0.1), 0, 1)
    pil = Image.fromarray(np.rint(pixels * 255).astype(np.uint8))
    pil = ImageEnhance.Contrast(pil).enhance(rng.uniform(0.9, 1.1))
    pil = ImageEnhance.Color(pil).enhance(rng.uniform(0.9, 1.1))
    hue, sat, value = pil.convert("HSV").split()
    delta = int(rng.integers(-25, 26))
    hue = hue.point([(i + delta) % 256 for i in range(256)])
    rgb = Image.merge("HSV", (hue, sat, value)).convert("RGB")
    return np.asarray(rgb, dtype=np.float32) / 255


def balance(
    pair: Pair,
    target: int,
    rng: RNG,
    *,
    probs: Array | None = None,
    top_k: int = 2,
    legacy: bool = False,
) -> Pair:
    """Retain minority originals, augment their hardest examples, downsample others."""
    x, y = dataset(*pair)
    if (
        type(target) is not int
        or not 1 <= target <= MAX_ROWS // CLASSES
        or type(top_k) is not int
        or top_k < 1
    ):
        raise ValueError("invalid target or top-k")
    if probs is not None and probs.shape != (len(y), CLASSES):
        raise ValueError("predictions must match training samples and classes")
    losses = None if probs is None else cross_entropy(y, probs)
    indices_by_class = groups(y)
    result = np.empty((CLASSES * target, *SHAPE), dtype=np.float32)
    for cls, indices in enumerate(indices_by_class):
        start = cls * target
        keep = rng.permutation(indices)[:target]
        result[start : start + len(keep)] = x[keep]
        if len(keep) < target:
            pool = (
                indices
                if losses is None
                else indices[np.argsort(-losses[indices], kind="stable")[:top_k]]
            )
            for j, source in enumerate(rng.choice(pool, target - len(keep))):
                result[start + len(keep) + j] = augment(x[source], rng, legacy=legacy)
    order = rng.permutation(len(result))
    return result[order], order // target
