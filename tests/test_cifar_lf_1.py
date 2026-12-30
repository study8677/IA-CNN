"""Offline tests for the cifar-lf-1 exporter (源代码/cifar-lf-1.py).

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
    """Build synthetic images/labels for every class."""
    images = []
    labels = []
    for cls in range(num_classes):
        count = per_class
        if short_class is not None and cls == short_class[0]:
            count = short_class[1]
        for i in range(count):
            image = np.full((32, 32, 3), cls, dtype=np.uint8)
            image[0, 0, 1] = i
            images.append(image)
            labels.append(cls)
    return np.stack(images), np.asarray(labels, dtype=np.int64)


class ValidateInputTests(unittest.TestCase):
    def test_valid_split_passes_validation(self):
        exporter = load_exporter()
        x_val, y_val = make_split()

        exporter.validate_input(x_val, y_val)

    def test_insufficient_class_raises(self):
        exporter = load_exporter()
        x_val, y_val = make_split(short_class=(3, 5))

        with self.assertRaises(exporter.ExportError) as ctx:
            exporter.validate_input(x_val, y_val)

        self.assertIn("class 3", str(ctx.exception))
        self.assertIn("need 8, found 5", str(ctx.exception))

    def test_mismatched_lengths_raise(self):
        exporter = load_exporter()
        x_val, y_val = make_split()
        with self.assertRaises(exporter.ExportError):
            exporter.validate_input(x_val, y_val[:-1])


class ExportDatasetTests(unittest.TestCase):
    def _run(self, tmpdir, *args):
        return subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            cwd=tmpdir,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def test_valid_input_stops_without_creating_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            x_val, y_val = make_split()
            np.savez(tmpdir / "cifar10_lt.npz", x_val=x_val, y_val=y_val)

            result = self._run(tmpdir)

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("sample selection for cifar-lf-1 is not implemented", result.stderr)
            self.assertIn("no output file was written", result.stderr)
            self.assertEqual(result.stdout, "")
            self.assertFalse((tmpdir / "cifar-lf-1.npz").exists())
            self.assertEqual(sorted(p.name for p in tmpdir.iterdir()), ["cifar10_lt.npz"])

    def test_valid_input_keeps_existing_output_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            x_val, y_val = make_split()
            np.savez(tmpdir / "cifar10_lt.npz", x_val=x_val, y_val=y_val)
            output = tmpdir / "cifar-lf-1.npz"
            original = b"previous output must not be replaced"
            output.write_bytes(original)

            result = self._run(tmpdir)

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("not implemented", result.stderr)
            self.assertEqual(output.read_bytes(), original)

    def test_incomplete_export_keeps_existing_output_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            x_val, y_val = make_split(short_class=(3, 5))
            np.savez(tmpdir / "cifar10_lt.npz", x_val=x_val, y_val=y_val)
            output = tmpdir / "cifar-lf-1.npz"
            original = b"previous output must not be replaced"
            output.write_bytes(original)

            result = self._run(tmpdir)

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("class 3", result.stderr)
            self.assertIn("need 8, found 5", result.stderr)
            self.assertEqual(output.read_bytes(), original)
            self.assertEqual(
                sorted(p.name for p in tmpdir.iterdir()),
                ["cifar-lf-1.npz", "cifar10_lt.npz"],
            )

    def test_incomplete_export_does_not_create_output_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            x_val, y_val = make_split(short_class=(9, 0))
            np.savez(tmpdir / "cifar10_lt.npz", x_val=x_val, y_val=y_val)

            result = self._run(tmpdir, "--output", "out.npz")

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

            result = self._run(tmpdir, "--output", str(output))

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("y_val", result.stderr)
            self.assertEqual(output.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
