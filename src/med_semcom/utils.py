"""Shared helpers: paths, seeding, hashing, config and structured I/O."""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw" / "slake"
IMG_DIR = DATA_RAW / "extracted" / "imgs"
ART = ROOT / "artifacts"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover
        pass


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: str | Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_hash(obj: Any) -> str:
    return sha256_bytes(json.dumps(obj, sort_keys=True, default=str).encode())[:16]


def load_yaml(p: str | Path) -> dict:
    with open(p) as f:
        return yaml.safe_load(f)


def config_hash(cfg: dict) -> str:
    return stable_hash(cfg)


def write_json(p: str | Path, obj: Any) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def read_json(p: str | Path) -> Any:
    with open(p) as f:
        return json.load(f)


def append_jsonl(p: str | Path, obj: Any) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.write(json.dumps(obj, default=_json_default) + "\n")


def read_jsonl(p: str | Path) -> list[dict]:
    p = Path(p)
    if not p.exists():
        return []
    with open(p) as f:
        return [json.loads(line) for line in f if line.strip()]


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def env_info() -> dict:
    info: dict[str, Any] = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    try:
        import platform

        import scipy
        import torch
        import transformers

        info.update(
            python=platform.python_version(),
            torch=torch.__version__,
            transformers=transformers.__version__,
            scipy=scipy.__version__,
            cuda=torch.cuda.is_available(),
            n_gpu=torch.cuda.device_count(),
        )
    except ImportError:
        pass
    try:
        info["host"] = subprocess.check_output(["hostname"]).decode().strip()
    except Exception:
        pass
    return info


def pick_free_gpus(n: int = 2, min_free_mb: int = 20000) -> list[int]:
    """Return indices of the n GPUs with most free memory (above threshold)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu", "--format=csv,noheader,nounits"]
        ).decode()
    except Exception:
        return []
    rows = []
    for line in out.strip().splitlines():
        idx, free, util = [int(x.strip()) for x in line.split(",")]
        if free >= min_free_mb:
            rows.append((free, -util, idx))
    rows.sort(reverse=True)
    return [r[2] for r in rows[:n]]
