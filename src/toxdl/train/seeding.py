"""Reproducibility.

Five seeds is the TDC protocol, and the whole uncertainty story later depends
on seed-to-seed variation being *real* variation rather than an artefact of
some library's unseeded global RNG.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy and torch (CPU + CUDA).

    deterministic=True additionally forces deterministic cuDNN kernels. It is
    off by default because it costs roughly 10-20% throughput and, for this
    project, run-to-run jitter from non-deterministic kernels is small next to
    the seed-to-seed spread we are deliberately measuring.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
