"""Offline command-line entry points shared with the original experiments."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from . import model
from .data import CLASSES, MAX_ROWS, Pair, load, read_npz, save, validate_output
from .metrics import report
from .sampling import LONG_TAIL, balance, split, subset


def positive(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = root.add_subparsers(dest="command", required=True)

    def command(
        name: str,
        help_text: str,
        *,
        data: bool = False,
        out: bool = False,
        net: bool = False,
    ) -> argparse.ArgumentParser:
        p = commands.add_parser(
            name, help=help_text, description=help_text, allow_abbrev=False
        )
        p.add_argument("--seed", type=int, default=42)
        if data:
            p.add_argument("--data", type=Path, required=True, help="local CIFAR .npz")
        if out:
            p.add_argument("--output", type=Path, required=True, help="new .npz file")
        if net:
            p.add_argument(
                "--weights", type=Path, required=name not in {"train", "balance"}
            )
            p.add_argument(
                "--trust-h5", action="store_true", help="allow trusted HDF5 weights"
            )
            p.add_argument(
                "--regularized", action="store_true", help="BatchNorm + Dropout"
            )
        return p

    p = command("inspect", "Print shapes and class counts", data=True)
    p.add_argument("--plot", action="store_true")
    p = command(
        "long-tail", "Cap each class and stratify train/validation", data=True, out=True
    )
    p.add_argument("--sizes", type=positive, nargs=CLASSES, default=LONG_TAIL)
    p.add_argument("--fraction", type=float, default=0.2)
    p = command(
        "subset", "Sample equal counts without replacement", data=True, out=True
    )
    p.add_argument("--target", type=positive, required=True)
    p.add_argument(
        "--layout",
        choices=("x_train_lt", "x_train", "x", "X_train_subset"),
        default="x_train_lt",
    )
    p.add_argument("--split", choices=("train", "val", "test"), default="train")
    p.add_argument(
        "--extra",
        type=Path,
        help="also include every other sample per class from this training set",
    )
    p = command(
        "balance",
        "Balance train using optional per-example probabilities or CNN weights",
        data=True,
        out=True,
        net=True,
    )
    p.add_argument("--target", type=positive, required=True)
    p.add_argument("--top-k", type=positive, default=2)
    p.add_argument("--predictions", type=Path, help="NPZ with probs in training order")
    p.add_argument(
        "--legacy", action="store_true", help="flip, small rotation, blur and brighten"
    )
    p = command(
        "train", "Train CNN and export numeric weights", data=True, out=True, net=True
    )
    p.add_argument("--epochs", type=positive, default=10)
    p.add_argument("--batch", type=positive, default=128)
    p.add_argument("--weighted", action="store_true")
    p.add_argument(
        "--entropy-target",
        type=positive,
        help="pretrain on smallest balanced subset then augment and retrain",
    )
    p.add_argument("--validation", type=Path, help="independent validation NPZ (x,y)")
    p.add_argument("--plot", action="store_true")
    p = command(
        "evaluate", "Evaluate weights on test or validation split", data=True, net=True
    )
    p.add_argument("--split", choices=("val", "test", "train"), default="test")
    p.add_argument("--plot", action="store_true")
    p = command("classify", "Classify a local image", net=True)
    p.add_argument("--image", type=Path, required=True)
    command(
        "convert",
        "Export trusted weights to numeric NPZ (PKL disabled)",
        out=True,
        net=True,
    )
    p = command("features", "Plot CNN feature maps", net=True)
    p.add_argument("--image", type=Path)
    p = command("augment", "Compare an image and its augmentation")
    p.add_argument("--image", type=Path, required=True)
    return root


def require(data: dict[str, Pair], name: str) -> Pair:
    if name not in data:
        raise ValueError(f"missing {name} data")
    return data[name]


def network(args: argparse.Namespace) -> Any:
    return model.build(args.seed, args.regularized, args.weights, args.trust_h5)


def run(args: argparse.Namespace) -> None:
    if not 0 <= args.seed < 2**32:
        raise ValueError("seed must be in [0, 2**32)")
    target = getattr(args, "target", None) or getattr(args, "entropy_target", None)
    if target and target > MAX_ROWS // CLASSES:
        raise ValueError("target exceeds dataset limit")
    if hasattr(args, "output"):
        validate_output(args.output)
    rng = np.random.default_rng(args.seed)
    cmd = args.command
    if cmd in ("features", "augment", "classify"):
        image = (
            model.image_data(args.image)
            if args.image
            else rng.random((32, 32, 3), dtype=np.float32)
        )
        if cmd == "classify":
            print(int(np.argmax(network(args).predict(image[None], verbose=0))))
        else:
            from .plots import show_image

            show_image(image, rng, network(args) if cmd == "features" else None)
        return
    if cmd == "convert":
        model.export(network(args), args.output)
        return
    data = load(args.data)
    if cmd == "inspect":
        for name, (x, y) in data.items():
            counts = np.bincount(y, minlength=CLASSES)
            print(name, x.shape, counts.tolist())
            if args.plot:
                from .plots import histogram

                histogram(counts)
        return
    if cmd == "subset":
        x, y = subset(require(data, args.split), (args.target,) * CLASSES, rng)
        if args.extra:
            a, b = require(load(args.extra), "train")
            idx = np.concatenate([np.flatnonzero(b == c)[::2] for c in range(CLASSES)])
            x, y = np.concatenate([x, a[idx]]), np.concatenate([y, b[idx]])
        save(args.output, layout=args.layout, train=(x, y))
        return
    if cmd in ("long-tail", "balance"):
        train = require(data, "train")
        if cmd == "long-tail":
            selected = subset(train, tuple(args.sizes), rng, cap=True)
            data["train"], data["val"] = split(selected, args.fraction, rng)
        else:
            probs = None
            if args.predictions:
                if args.weights:
                    raise ValueError("choose predictions or weights")
                probs = read_npz(args.predictions).get("probs")
                if probs is None:
                    raise ValueError("missing probs array")
            elif args.weights:
                probs = network(args).predict(train[0], verbose=0)
            data["train"] = balance(
                train,
                args.target,
                rng,
                probs=probs,
                top_k=args.top_k,
                legacy=args.legacy,
            )
        save(args.output, layout="x_train_lt", **data)
        return

    history = None
    if cmd == "train":
        train = require(data, "train")
        if args.validation:
            if args.validation.samefile(args.data):
                raise ValueError("validation must be independent")
            val = require(load(args.validation), "train")
        elif "val" in data:
            val = data["val"]
        else:
            train, val = split(train, 0.2, rng)
        net = network(args)
        history = model.fit(
            net,
            train,
            val,
            rng,
            args.epochs,
            args.batch,
            args.weighted,
            args.entropy_target,
        )
        model.export(net, args.output)
        x, y = data.get("test", val)
    else:
        x, y = require(data, args.split)
        net = network(args)
    stats = report(y, net.predict(x, verbose=0))
    print(json.dumps(stats, allow_nan=False))
    if args.plot:
        from .plots import evaluation

        evaluation(stats, history)


def main(argv: list[str] | None = None) -> int:
    root = parser()
    args = root.parse_args(argv)
    try:
        run(args)
    except (ValueError, OSError, ImportError, OverflowError) as exc:
        root.error(str(exc))
    return 0


def legacy(*defaults: str) -> int:
    return main([*defaults, *sys.argv[1:]])
