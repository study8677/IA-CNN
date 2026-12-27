"""兼容入口。使用 --help 查看参数。"""


def print_hi(name):
    print(f"Hi, {name}")


if __name__ == "__main__":
    from ia_cnn.cli import legacy

    raise SystemExit(legacy())
