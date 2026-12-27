"""兼容入口。使用 --help 查看参数。"""

if __name__ == "__main__":
    from ia_cnn.cli import legacy

    raise SystemExit(
        legacy("long-tail", "--data", "cifar10.npz", "--output", "cifar10_lt.npz")
    )
