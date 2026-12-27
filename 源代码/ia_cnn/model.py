"""Optional TensorFlow adapter. Build the graph locally, restore only weights."""

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .data import CLASSES, SHAPE, Array, Pair, output, read_npz
from .sampling import RNG, balance, groups, subset


def build(
    seed: int,
    regularized: bool = False,
    weights: Path | None = None,
    trust_h5: bool = False,
) -> Any:
    if weights is not None:
        if weights.suffix not in {".npz", ".h5"} or not weights.is_file():
            raise ValueError("provide a local .npz or .h5 weights file")
        if weights.suffix == ".h5" and not trust_h5:
            raise ValueError("only use trusted HDF5 weights with --trust-h5")
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)
    layers = tf.keras.layers
    net = tf.keras.Sequential([layers.Input(shape=SHAPE)])
    for filters in (32, 64, 128):
        net.add(layers.Conv2D(filters, 3, activation="relu"))
        if regularized:
            net.add(layers.BatchNormalization(momentum=0.9, epsilon=1e-5))
        net.add(layers.MaxPooling2D(2))
    if regularized:
        net.add(layers.Dropout(0.25))
    net.add(layers.Flatten())
    net.add(layers.Dense(128, activation="relu"))
    if regularized:
        net.add(layers.BatchNormalization(momentum=0.9, epsilon=1e-5))
        net.add(layers.Dropout(0.25))
    net.add(layers.Dense(CLASSES, activation="softmax"))
    if weights is not None:
        if weights.suffix == ".npz":
            arrays = read_npz(weights)
            names = [f"w{i}" for i in range(len(net.weights))]
            if arrays.keys() != set(names):
                raise ValueError("incompatible weight keys")
            net.set_weights([arrays[key] for key in names])
        else:
            net.load_weights(str(weights))
        if not all(np.isfinite(w).all() for w in net.get_weights()):
            raise ValueError("non-finite model weights")
    net.compile(
        optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"]
    )
    return net


def export(net: Any, path: Path) -> None:
    weights = net.get_weights()
    if not all(np.isfinite(w).all() for w in weights):
        raise ValueError("non-finite model weights")
    with output(path, ".npz") as temp:
        np.savez(
            temp, allow_pickle=False, **{f"w{i}": w for i, w in enumerate(weights)}
        )


def fit(
    net: Any,
    train: Pair,
    val: Pair,
    rng: RNG,
    epochs: int,
    batch: int,
    weighted: bool,
    target: int | None,
) -> Any:
    x, y = train
    if target is not None:
        smallest = min(map(len, groups(y)))
        initial = subset(train, (smallest,) * CLASSES, rng)
        net.fit(*initial, epochs=epochs, batch_size=batch, validation_data=val)
        x, y = balance(train, target, rng, probs=net.predict(x, verbose=0))
    weights = None
    if weighted:
        counts = np.bincount(y)
        weights = {
            int(i): len(y) / (len(np.nonzero(counts)[0]) * int(counts[i]))
            for i in np.flatnonzero(counts)
        }
    return net.fit(
        x, y, epochs=epochs, batch_size=batch, validation_data=val, class_weight=weights
    )


def image_data(path: Path) -> Array:
    with Image.open(path, formats=["JPEG", "PNG"]) as image:
        if image.width * image.height > 16_000_000:
            raise ValueError("image exceeds 16 megapixels")
        return np.asarray(image.convert("RGB").resize((32, 32)), dtype=np.float32) / 255
