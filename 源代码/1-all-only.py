"""兼容入口。使用 --help 查看参数。"""


def random_image_augmentation(image):
    import numpy as np
    from ia_cnn.sampling import augment

    x = np.asarray(image)
    if x.dtype == np.uint8:
        x = x.astype(np.float32) / 255
    return augment(x, np.random.default_rng())


def evaluate_model(model, X, y_true):
    import numpy as np
    from ia_cnn.metrics import report

    stats = report(y_true, model.predict(X))
    return np.asarray(stats["confusion"]), str(stats)


if __name__ == "__main__":
    from ia_cnn.cli import legacy

    raise SystemExit(
        legacy(
            "train",
            "--data",
            "cifar10_lt.npz",
            "--validation",
            "shiyan2ceshiji/data.npz",
            "--weights",
            "cifar10_model.npz",
            "--output",
            "benchmark.npz",
            "--plot",
        )
    )
