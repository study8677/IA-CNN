"""兼容入口。使用 --help 查看参数。"""

if __name__ == "__main__":
    from ia_cnn.cli import legacy

    raise SystemExit(
        legacy(
            "balance",
            "--data",
            "cifar10_lt.npz",
            "--target",
            "16",
            "--legacy",
            "--output",
            "cifar10_lt_new-16num.npz",
        )
    )
