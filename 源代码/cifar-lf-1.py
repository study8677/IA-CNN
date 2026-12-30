"""Validate inputs for the cifar-lf-1 sample dataset (x_val/y_val in cifar10_lt.npz).

The project does not document a selection policy for the 80-row cifar-lf-1
sample set, so this script does not pick examples. It checks the input, then
stops with an explicit diagnostic before creating or overwriting the output
file. When a selection policy is documented, add it here and write the output
through a temporary file.
"""

import argparse

import numpy as np

SAMPLES_PER_CLASS = 8
NUM_CLASSES = 10
EXPECTED_SIZE = SAMPLES_PER_CLASS * NUM_CLASSES

SELECTION_UNFINISHED = (
    "sample selection for cifar-lf-1 is not implemented because the project "
    "does not document a selection policy; no output file was written"
)


class ExportError(ValueError):
    """Raised when the input cannot fill the cifar-lf-1 sample set."""


def validate_input(x_val, y_val, samples_per_class=SAMPLES_PER_CLASS, num_classes=NUM_CLASSES):
    """Check that the input has enough labelled examples for the 80-row output."""
    x_val = np.asarray(x_val)
    labels = np.asarray(y_val).reshape(-1)

    if x_val.ndim != 4:
        raise ExportError(f"x_val must have shape (n, height, width, channels), got {x_val.shape}")
    if x_val.shape[0] != labels.shape[0]:
        raise ExportError(
            f"x_val has {x_val.shape[0]} images but y_val has {labels.shape[0]} labels"
        )

    missing = []
    for cls in range(num_classes):
        found = int(np.count_nonzero(labels == cls))
        if found < samples_per_class:
            missing.append(f"class {cls}: need {samples_per_class}, found {found}")

    if missing:
        raise ExportError(
            "not enough examples to build cifar-lf-1 (" + "; ".join(missing) + ")"
        )


def export_dataset(input_path, output_path):
    """Validate the input, then stop before touching `output_path`.

    `output_path` is accepted for command-line compatibility. Nothing is
    created or replaced because the sample selection is unfinished.
    """
    with np.load(input_path) as data:
        missing_keys = [key for key in ("x_val", "y_val") if key not in data.files]
        if missing_keys:
            raise ExportError("input file is missing required arrays: " + ", ".join(missing_keys))
        x_val = data["x_val"]
        y_val = data["y_val"]

    validate_input(x_val, y_val)
    raise ExportError(SELECTION_UNFINISHED)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="cifar10_lt.npz", help="NPZ file with x_val and y_val")
    parser.add_argument(
        "--output",
        default="cifar-lf-1.npz",
        help="NPZ file to write (not written while selection is unfinished)",
    )
    args = parser.parse_args(argv)

    try:
        export_dataset(args.input, args.output)
    except (ExportError, OSError) as exc:
        raise SystemExit(f"cifar-lf-1 export failed: {exc}") from exc


if __name__ == "__main__":
    main()
