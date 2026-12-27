"""兼容入口。使用 --help 查看参数。"""

if __name__ == "__main__":
    from ia_cnn.cli import legacy

    raise SystemExit(
        legacy(
            "train",
            "--data",
            "cifar10.npz",
            "--epochs",
            "200",
            "--weighted",
            "--output",
            "my_model-2.npz",
            "--plot",
        )
    )
