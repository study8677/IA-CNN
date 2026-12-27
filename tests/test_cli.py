import json
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import matplotlib.pyplot as plt
import numpy as np
import pytest
from ia_cnn import model
from ia_cnn.cli import legacy, main
from ia_cnn.data import Pair, load, save
from PIL import Image

SCRIPTS = Path(__file__).resolve().parents[1] / "源代码"


@pytest.fixture(autouse=True)
def headless(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(plt, "show", lambda: plt.gcf().canvas.draw())


def test_script_imports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    paths = list(SCRIPTS.glob("*.py"))
    assert len(paths) >= 32
    for path in paths:
        runpy.run_path(str(path))
    assert not list(tmp_path.iterdir())
    assert capsys.readouterr() == ("", "")


def test_legacy_subprocess(tmp_path: Path, samples: Pair) -> None:
    save(tmp_path / "input.npz", train=samples)
    subprocess.run(
        [
            sys.executable,
            "-W",
            "error",
            str(SCRIPTS / "balanced.py"),
            "--data",
            "input.npz",
            "--output",
            "lt.npz",
        ],
        cwd=tmp_path,
        check=True,
    )
    assert len(load(tmp_path / "lt.npz")["val"][0]) == 10


def test_pipeline(
    tmp_path: Path,
    samples: Pair,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    x, y = samples
    np.savez("raw.npz", x_train=x, y_train=y[:, None], x_test=x[:3], y_test=y[:3])
    assert (
        main(
            "long-tail --data raw.npz --output lt.npz --sizes 8 6 6 6 6 6 6 6 4 2".split()
        )
        == 0
    )
    lt = load(Path("lt.npz"))
    np.testing.assert_array_equal(np.bincount(lt["train"][1]), [5] * 8 + [3, 1])
    np.savez("scores.npz", probs=np.eye(10)[lt["train"][1]])
    for i in range(2):
        main(
            f"balance --target 4 --data lt.npz --predictions scores.npz --output out{i}.npz".split()
        )
    a, b = load(Path("out0.npz")), load(Path("out1.npz"))
    for name in ("val", "test"):
        for j in (0, 1):
            np.testing.assert_array_equal(lt[name][j], a[name][j])
    for j in (0, 1):
        np.testing.assert_array_equal(a["train"][j], b["train"][j])
    np.testing.assert_array_equal(np.bincount(a["train"][1]), [4] * 10)
    main("subset --data out0.npz --extra lt.npz --output sample.npz --target 1".split())
    np.testing.assert_array_equal(
        np.bincount(load(Path("sample.npz"))["train"][1]), [4] * 8 + [3, 2]
    )
    monkeypatch.setattr(sys, "argv", ["script", "--data", "sample.npz", "--plot"])
    assert legacy("inspect") == 0
    assert "train (37, 32, 32, 3)" in capsys.readouterr().out
    plt.close("all")


@pytest.mark.parametrize(
    "command",
    [
        "inspect --data no.npz",
        "inspect --data example.npz --seed -1",
        "balance --data example.npz --target 0 --output x.npz",
        "balance --data example.npz --target 10001 --output x.npz",
        "balance --data example.npz --target 1 --output x.npz --predictions example.npz",
        "balance --data example.npz --target 1 --output x.npz --predictions example.npz --weights net.npz",
        "evaluate --data example.npz --weights net.npz",
        "train --data example.npz --validation example.npz --output x.npz",
        "train --data example.npz --output x.npz --epochs 0",
        "convert --weights weights.h5 --output x.npz",
        "convert --weights example.pkl --output x.npz",
        "long-tail --data example.npz --output x.npz --fraction nan",
    ],
)
def test_cli_errors(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    samples: Pair,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    save(Path("example.npz"), train=samples)
    Path("weights.h5").touch()
    with pytest.raises(SystemExit) as exc:
        main(command.split())
    assert exc.value.code == 2
    assert "error:" in capsys.readouterr().err
    assert not Path("x.npz").exists()


@pytest.fixture
def keras(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> MagicMock:
    monkeypatch.chdir(tmp_path)
    backend = MagicMock()
    tf = SimpleNamespace(keras=backend)
    monkeypatch.setitem(sys.modules, "tensorflow", tf)
    net = tf.keras.Sequential.return_value
    net.weights = [object()]
    net.get_weights.return_value = [np.ones((2, 3), dtype=np.float32)]
    net.predict.side_effect = lambda x, verbose: np.full((len(x), 10), 0.1)
    net.fit.return_value = SimpleNamespace(
        history={
            "loss": [1.0],
            "val_loss": [1.1],
            "accuracy": [0.5],
            "val_accuracy": [0.4],
        }
    )
    return backend


def test_train_roundtrip(
    keras: MagicMock, samples: Pair, capsys: pytest.CaptureFixture[str]
) -> None:
    net = keras.Sequential.return_value
    save(Path("full.npz"), train=samples)
    main(
        "train --data full.npz --epochs 1 --weighted --batch 4 --regularized --entropy-target 6 --output model.npz --plot".split()
    )
    assert (
        keras.layers.Conv2D.call_count == 3
        and keras.layers.BatchNormalization.call_count == 4
    )
    assert keras.layers.Dropout.call_count == 2
    assert net.fit.call_count == 2
    args = net.fit.call_args
    assert args.kwargs["class_weight"] == dict.fromkeys(range(10), 1.0)
    assert args.kwargs["batch_size"] == 4
    assert len(args.args[0]) == 60
    assert len(args.kwargs["validation_data"][0]) == 10
    assert json.loads(capsys.readouterr().out)["accuracy"] == 0.1
    plt.close("all")
    main(
        "evaluate --data full.npz --split train --weights model.npz --regularized".split()
    )
    np.testing.assert_array_equal(net.set_weights.call_args.args[0][0], np.ones((2, 3)))
    assert json.loads(capsys.readouterr().out)["loss"] == pytest.approx(np.log(10))
    main(
        "balance --data full.npz --target 7 --weights model.npz --output larger.npz".split()
    )
    assert len(load(Path("larger.npz"))["train"][1]) == 70


def test_held_out_and_weighted(keras: MagicMock, samples: Pair) -> None:
    x, y = samples
    save(Path("data.npz"), train=(x[3:], y[3:]), val=samples, test=(x[:2], y[:2]))
    save(Path("separate.npz"), train=(x[:3], y[:3]))
    main("train --data data.npz --weighted --output a.npz".split())
    net = keras.Sequential.return_value
    assert net.fit.call_args.kwargs["class_weight"][0] == pytest.approx(57 / 30)
    assert len(net.fit.call_args.kwargs["validation_data"][0]) == 60
    assert len(net.predict.call_args.args[0]) == 2
    main("train --data data.npz --output b.npz --validation separate.npz".split())
    assert len(net.fit.call_args.kwargs["validation_data"][0]) == 3


def test_conversion_and_images(
    keras: MagicMock, capsys: pytest.CaptureFixture[str]
) -> None:
    Path("local.h5").touch()
    main("convert --weights local.h5 --trust-h5 --output numeric.npz".split())
    net = keras.Sequential.return_value
    net.load_weights.assert_called_once_with("local.h5")
    Image.new("L", (48, 52), 255).save("white.png")
    main("classify --image white.png --weights numeric.npz".split())
    assert capsys.readouterr().out == "0\n"
    np.testing.assert_array_equal(
        net.predict.call_args.args[0], np.ones((1, 32, 32, 3))
    )
    main("augment --image white.png".split())
    assert len(plt.gcf().axes) == 2
    plt.close("all")


def test_weights_validation(keras: MagicMock) -> None:
    path = Path("wrong.npz")
    np.savez(path, bad=np.ones(1))
    with pytest.raises(ValueError, match="keys"):
        model.build(0, weights=path)
    net = keras.Sequential.return_value
    net.get_weights.return_value = [np.array([np.nan])]
    with pytest.raises(ValueError, match="finite"):
        model.export(net, Path("new.npz"))
    np.savez(path, w0=np.ones(1))
    with pytest.raises(ValueError, match="finite"):
        model.build(0, weights=path)


def test_module_and_layout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    samples: Pair,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    save(Path("data.npz"), train=samples)
    main("subset --layout x --data data.npz --target 2 --output subset.npz".split())
    with np.load("subset.npz", allow_pickle=False) as z:
        assert set(z.files) == {"x", "y"}
    main("balance --legacy --data subset.npz --target 3 --output result.npz".split())
    monkeypatch.setattr(sys, "argv", ["ia-cnn", "inspect", "--data", "result.npz"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("ia_cnn", run_name="__main__")
    assert exc.value.code == 0
    assert "train (30," in capsys.readouterr().out


def test_features(keras: MagicMock) -> None:
    class Conv:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self.output = object()
            self.name = "conv"

    keras.layers.Conv2D = Conv
    keras.layers.MaxPooling2D = Conv
    keras.Sequential.return_value.layers = [Conv(), object()]
    keras.Model.return_value.predict.return_value = np.ones((1, 4, 4, 3))
    Path("model.h5").touch()
    main("features --weights model.h5 --trust-h5".split())
    assert len(plt.gcf().axes) == 8
    assert sum(len(ax.images) for ax in plt.gcf().axes) == 3
    plt.close("all")


@pytest.mark.parametrize(
    "script",
    [
        "可视化100次迭代的混淆矩阵",
        "实验二画图",
        "毕设画图",
        "可视化表示查准率",
        "可视化模型",
    ],
)
def test_original_plots(script: str) -> None:
    runpy.run_path(str(SCRIPTS / f"{script}.py"), run_name="__main__")
    assert len(plt.gcf().axes) == 1
    plt.close("all")


def test_legacy_entropy_helpers(samples: Pair) -> None:
    helpers = runpy.run_path(str(SCRIPTS / "finally.py"))
    x, y = samples
    p = np.eye(10)[y]
    p[11] = np.roll(p[11], 1)
    net = MagicMock()
    net.predict.return_value = p
    assert helpers["get_max_entropy_idx"](x, np.eye(10)[y], net) == 11
    assert helpers["is_balanced"](np.eye(10)[y])
    net.predict.assert_called_once()
