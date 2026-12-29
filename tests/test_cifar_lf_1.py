"""Offline tests for the cifar-lf-1 sample exporter (源代码/cifar-lf-1.py).

They use synthetic data only, so no CIFAR download or training is needed.
Run with: python -m unittest discover -s tests -p "test_cifar_lf_1.py" -v
"""

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "源代码" / "cifar-lf-1.py"


def load_exporter():
    spec = importlib.util.spec_from_file_location("cifar_lf_1", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_split(per_class=10, num_classes=10, short_class=None):
    """Build synthetic images/labels whose classes are not stored in order."""
    images = []
    labels = []
    for cls in range(num_classes):
        count = per_class
        if short_class is not None and cls == short_class[0]:
            count = short_class[1]
        for i in range(count):
            image = np.full((32, 32, 3), cls, dtype=np.uint8)
            image[0, 0, 0] = cls
            image[0, 0, 1] = i
            images.append(image)
            labels.append(cls)
    # Reverse the order so the first 8 rows are not already the selected set.
    return np.stack(images)[::-1], np.asarray(labels, dtype=np.int64)[::-1]


def expected_selection(x_val, y_val, samples_per_class=8, num_classes=10):
    xs = []
    ys = []
    for cls in range(num_classes):
        idx = np.flatnonzero(y_val == cls)[:samples_per_class]
        xs.append(x_val[idx])
        ys.append(y_val[idx])
    return np.concatenate(xs), np.concatenate(ys)


class SelectExamplesTests(unittest.TestCase):
    def test_selects_first_eight_examples_per_class_with_labels(self):
        exporter = load_exporter()
        x_val, y_val = make_split()

        x_out, y_out = exporter.select_examples(x_val, y_val)
        want_x, want_y = expected_selection(x_val, y_val)

        self.assertEqual(x_out.shape, (80, 32, 32, 3))
        self.assertEqual(x_out.dtype, np.float32)
        self.assertEqual(y_out.shape, (80,))
        np.testing.assert_array_equal(y_out, np.repeat(np.arange(10), 8))
        np.testing.assert_array_equal(x_out, want_x.astype(np.float32))
        np.testing.assert_array_equal(y_out, want_y)
        # Labels still belong to the source examples they were selected with:
        # the first eight examples of each class, in their original order.
        for cls in range(10):
            start = cls * 8
            block = x_out[start : start + 8]
            source_rows = x_val[np.flatnonzero(y_val == cls)[:8]]
            np.testing.assert_array_equal(block[:, 0, 0, 0], np.full(8, cls))
            np.testing.assert_array_equal(block[:, 0, 0, 1], source_rows[:, 0, 0, 1])
            self.assertTrue(np.all(y_out[start : start + 8] == cls))
            np.testing.assert_array_equal(block, source_rows.astype(np.float32))

    def test_insufficient_class_raises_before_returning_arrays(self):
        exporter = load_exporter()
        x_val, y_val = make_split(short_class=(3, 5))

        with self.assertRaises(exporter.ExportError) as ctx:
            exporter.select_examples(x_val, y_val)

        self.assertIn("class 3", str(ctx.exception))
        self.assertIn("need 8, found 5", str(ctx.exception))

    def test_mismatched_lengths_raise(self):
        exporter = load_exporter()
        x_val, y_val = make_split()
        with self.assertRaises(exporter.ExportError):
            exporter.select_examples(x_val, y_val[:-1])


class ExportDatasetTests(unittest.TestCase):
    def test_cli_exports_valid_synthetic_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            x_val, y_val = make_split()
            np.savez(tmpdir / "cifar10_lt.npz", x_val=x_val, y_val=y_val)

            result = subprocess.run(
                [sys.executable, str(SCRIPT)],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=60,
            )

            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertIn("(80, 32, 32, 3)", result.stdout)
            self.assertIn("(80,)", result.stdout)

            with np.load(tmpdir / "cifar-lf-1.npz") as saved:
                self.assertEqual(sorted(saved.files), ["x_train", "y_train"])
                x_out, y_out = saved["x_train"], saved["y_train"]
            want_x, want_y = expected_selection(x_val, y_val)
            self.assertEqual(x_out.shape, (80, 32, 32, 3))
            self.assertEqual(x_out.dtype, np.float32)
            np.testing.assert_array_equal(x_out, want_x.astype(np.float32))
            np.testing.assert_array_equal(y_out, want_y)

    def test_incomplete_export_keeps_existing_output_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            x_val, y_val = make_split(short_class=(3, 5))
            np.savez(tmpdir / "cifar10_lt.npz", x_val=x_val, y_val=y_val)
            output = tmpdir / "cifar-lf-1.npz"
            original = b"previous complete output must not be replaced"
            output.write_bytes(original)

            result = subprocess.run(
                [sys.executable, str(SCRIPT)],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=60,
            )

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("class 3", result.stderr)
            self.assertIn("need 8, found 5", result.stderr)
            self.assertNotIn("(80, 32, 32, 3)", result.stdout)
            self.assertEqual(output.read_bytes(), original)
            leftovers = sorted(p.name for p in tmpdir.iterdir())
            self.assertEqual(leftovers, ["cifar-lf-1.npz", "cifar10_lt.npz"])

    def test_incomplete_export_does_not_create_output_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            x_val, y_val = make_split(short_class=(9, 0))
            np.savez(tmpdir / "cifar10_lt.npz", x_val=x_val, y_val=y_val)

            result = subprocess.run(
                [sys.executable, str(SCRIPT), "--output", "out.npz"],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=60,
            )

            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((tmpdir / "out.npz").exists())
            self.assertIn("class 9", result.stderr)

    def test_missing_arrays_raise_clear_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            x_val, _ = make_split()
            np.savez(tmpdir / "cifar10_lt.npz", x_val=x_val)
            output = tmpdir / "cifar-lf-1.npz"
            original = b"keep me"
            output.write_bytes(original)

            result = subprocess.run(
                [sys.executable, str(SCRIPT), "--output", str(output)],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=60,
            )

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("y_val", result.stderr)
            self.assertEqual(output.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
