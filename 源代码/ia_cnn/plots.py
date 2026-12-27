"""Optional plots. Keep plotting imports out of dataset and CLI startup."""

from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from .data import Array
from .sampling import RNG, augment


def histogram(counts: Array) -> None:
    _, ax = plt.subplots()
    ax.bar(np.arange(len(counts)), counts)
    ax.set(xlabel="Class", ylabel="Samples")
    plt.show()


def heatmap(matrix: Array, title: str) -> None:
    _, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(matrix, cmap="Blues")
    ax.set(xlabel="Predicted", ylabel="True", title=title)
    for (i, j), n in np.ndenumerate(matrix):
        ax.text(
            j,
            i,
            str(n),
            ha="center",
            va="center",
            color="white" if n > matrix.max() / 2 else "black",
        )
    plt.show()


def evaluation(stats: dict[str, Any], history: Any) -> None:
    if history is not None:
        _, axes = plt.subplots(1, 2)
        for metric, ax in zip(("loss", "accuracy"), axes, strict=True):
            for key in (metric, "val_" + metric):
                ax.plot(history.history[key], label=key)
            ax.legend()
        plt.show()
    heatmap(np.asarray(stats["confusion"]), "Confusion matrix")


def show_image(image: Array, rng: RNG, net: Any) -> None:
    if net is None:
        _, axes = plt.subplots(1, 2)
        axes[0].imshow(image)
        axes[1].imshow(augment(image, rng))
        plt.show()
        return
    import tensorflow as tf

    for layer in net.layers:
        if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.MaxPooling2D)):
            extractor = tf.keras.Model(inputs=net.inputs[0], outputs=layer.output)
            features = extractor.predict(image[None], verbose=0)[0]
            _, axes = plt.subplots((features.shape[-1] + 7) // 8, 8, squeeze=False)
            for i, ax in enumerate(axes.flat):
                ax.axis("off")
                if i < features.shape[-1]:
                    ax.imshow(features[:, :, i], cmap="gray")
            plt.suptitle(layer.name)
            plt.show()
