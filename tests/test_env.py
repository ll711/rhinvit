import os
from pathlib import Path

import torch


def test_docker_environment():
    assert Path("/.dockerenv").exists(), "tests must run inside the Docker container"
    assert Path("/workspace/datasets/ap10k/ap-10k/annotations/ap10k-train-split1.json").exists()


def test_pytorch_cuda():
    assert torch.cuda.is_available()
    x = torch.randn(512, 512, device="cuda")
    y = x @ x
    torch.cuda.synchronize()
    assert torch.isfinite(y).all()
    assert torch.version.cuda is not None
