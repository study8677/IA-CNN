"""兼容入口。使用 --help 查看参数。"""

if __name__ == "__main__":
    from ia_cnn.cli import legacy

    raise SystemExit(
        legacy(
            "train",
            "--data",
            "cifar10_lt_balanced.npz",
            "--regularized",
            "--weighted",
            "--epochs",
            "100",
            "--batch",
            "256",
            "--output",
            "my_model-cifar-lf-2.npz",
            "--plot",
        )
    )
