"""兼容入口。使用 --help 查看参数。"""


def get_max_entropy_idx(x, y, model):
    import numpy as np
    from ia_cnn.sampling import cross_entropy

    return int(np.argmax(cross_entropy(np.asarray(y), np.asarray(model.predict(x)))))


def is_balanced(y):
    from ia_cnn.sampling import is_balanced as check

    return check(y)


if __name__ == "__main__":
    from ia_cnn.cli import legacy

    raise SystemExit(
        legacy(
            "train",
            "--data",
            "cifar10.npz",
            "--epochs",
            "50",
            "--batch",
            "64",
            "--entropy-target",
            "5000",
            "--output",
            "balanced-model.npz",
        )
    )
