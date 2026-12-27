"""兼容入口。使用 --help 查看参数。"""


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
            "--weights",
            "fan.npz",
            "--output",
            "experiment2.npz",
            "--batch",
            "32",
            "--plot",
        )
    )
