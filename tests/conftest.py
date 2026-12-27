import os
import socket
from typing import NoReturn

import numpy as np
import pytest
from ia_cnn.data import Pair

os.environ["MPLBACKEND"] = "Agg"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    def blocked(*args: object, **kwargs: object) -> NoReturn:
        raise AssertionError("network access is disabled")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)


@pytest.fixture
def samples() -> Pair:
    y = np.repeat(np.arange(10), 6)
    x = np.zeros((len(y), 32, 32, 3), dtype=np.uint8)
    x[..., 0] = y[:, None, None] * 20
    x[..., 1] = np.arange(len(y))[:, None, None]
    x[..., 2] = 255
    return x, y
