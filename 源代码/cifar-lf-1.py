"""兼容入口。使用 --help 查看参数。"""

if __name__ == "__main__":
    from ia_cnn.cli import legacy

    raise SystemExit(
        legacy(
            "subset",
            "--layout",
            "x_train",
            "--data",
            "cifar10_lt.npz",
            "--split",
            "train",
            "--target",
            "8",
            "--output",
            "cifar-lf-1.npz",
        )
    )
