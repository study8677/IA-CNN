"""兼容入口。使用 --help 查看参数。"""

if __name__ == "__main__":
    from ia_cnn.cli import legacy

    raise SystemExit(
        legacy(
            "evaluate",
            "--data",
            "cifar10_lt.npz",
            "--weights",
            "my_model-cifar-lf-1.npz",
            "--regularized",
        )
    )
