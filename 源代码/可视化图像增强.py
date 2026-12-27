"""兼容入口。使用 --help 查看参数。"""


def random_image_augmentation(image):
    import numpy as np
    from ia_cnn.sampling import augment

    x = np.asarray(image)
    if x.dtype == np.uint8:
        x = x.astype(np.float32) / 255
    return augment(x, np.random.default_rng())


if __name__ == "__main__":
    from ia_cnn.cli import legacy

    raise SystemExit(legacy("augment", "--image", "123.jpg"))
