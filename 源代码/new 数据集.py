"""兼容入口。使用 --help 查看参数。"""

if __name__ == "__main__":
    from ia_cnn.cli import legacy

    raise SystemExit(
        legacy(
            "subset",
            "--layout",
            "x",
            "--data",
            "cifar10.npz",
            "--extra",
            "循环五次.npz",
            "--target",
            "3000",
            "--output",
            "shiyan2ceshiji/data.npz",
        )
    )
