"""Build the cifar-lf-1 sample dataset from x_val/y_val in cifar10_lt.npz.

Selection policy (matches the "# 第10类有8个样本" note and the 80-row output):
for each class label 0..9 in ascending order, take the first 8 examples of that
class from x_val/y_val, keeping each image's label and its source order. If any
class has fewer than 8 examples, the exporter stops with a diagnostic and does
not create or overwrite the output file.
"""

import argparse
import os
import tempfile

import numpy as np

SAMPLES_PER_CLASS = 8
NUM_CLASSES = 10
EXPECTED_SIZE = SAMPLES_PER_CLASS * NUM_CLASSES


class ExportError(ValueError):
    """Raised when the input cannot fill the cifar-lf-1 sample set."""


def select_examples(
    x_val,
    y_val,
    samples_per_class=SAMPLES_PER_CLASS,
    num_classes=NUM_CLASSES,
):
    """Pick the first `samples_per_class` examples of every class label."""
    x_val = np.asarray(x_val)
    labels = np.asarray(y_val).reshape(-1)

    if x_val.ndim != 4:
        raise ExportError(f"x_val must have shape (n, height, width, channels), got {x_val.shape}")
    if x_val.shape[0] != labels.shape[0]:
        raise ExportError(
            f"x_val has {x_val.shape[0]} images but y_val has {labels.shape[0]} labels"
        )

    selected_x = []
    selected_y = []
    missing = []
    for cls in range(num_classes):
        indices = np.flatnonzero(labels == cls)
        if indices.size < samples_per_class:
            missing.append(f"class {cls}: need {samples_per_class}, found {indices.size}")
            continue
        chosen = indices[:samples_per_class]
        selected_x.append(x_val[chosen])
        selected_y.append(labels[chosen])

    if missing:
        raise ExportError(
            "not enough examples to build cifar-lf-1 (" + "; ".join(missing) + ")"
        )

    return (
        np.concatenate(selected_x, axis=0).astype(np.float32),
        np.concatenate(selected_y, axis=0).astype(int),
    )


def export_dataset(input_path, output_path):
    """Read `input_path`, validate and select the samples, then write `output_path`.

    The output is written to a temporary file next to `output_path` and moved
    into place only after the whole dataset is ready, so a failed export never
    replaces an existing output file.
    """
    with np.load(input_path) as data:
        missing_keys = [key for key in ("x_val", "y_val") if key not in data.files]
        if missing_keys:
            raise ExportError("input file is missing required arrays: " + ", ".join(missing_keys))
        x_val = data["x_val"]
        y_val = data["y_val"]

    x_cifar_lf_1, y_cifar_lf_1 = select_examples(x_val, y_val)

    output_path = os.path.abspath(output_path)
    out_dir = os.path.dirname(output_path) or "."
    fd, tmp_path = tempfile.mkstemp(prefix=".cifar-lf-1-", suffix=".npz", dir=out_dir)
    os.close(fd)
    try:
        np.savez(tmp_path, x_train=x_cifar_lf_1, y_train=y_cifar_lf_1)
        os.replace(tmp_path, output_path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise

    return x_cifar_lf_1, y_cifar_lf_1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="cifar10_lt.npz", help="NPZ file with x_val and y_val")
    parser.add_argument("--output", default="cifar-lf-1.npz", help="NPZ file to write")
    args = parser.parse_args(argv)

    try:
        x_cifar_lf_1, y_cifar_lf_1 = export_dataset(args.input, args.output)
    except (ExportError, OSError) as exc:
        raise SystemExit(f"cifar-lf-1 export failed: {exc}") from exc

    print(x_cifar_lf_1.shape)
    print(y_cifar_lf_1.shape)


if __name__ == "__main__":
    main()
