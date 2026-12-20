"""Environment preflight: Python/packages, GPUs and free memory, HF access to MedGemma, data presence."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from med_semcom.utils import ART, DATA_RAW, env_info, pick_free_gpus, write_json


def main() -> None:
    info = env_info()
    info["free_gpus_ge20GB"] = pick_free_gpus(8)
    try:
        import torch

        info["gpus"] = [{"i": i, "name": torch.cuda.get_device_name(i)} for i in range(torch.cuda.device_count())]
    except Exception as e:  # pragma: no cover
        info["gpus_error"] = repr(e)
    try:
        from huggingface_hub import model_info

        mi = model_info("google/medgemma-1.5-4b-it")
        info["medgemma_access"] = {"ok": True, "sha": mi.sha}
    except Exception as e:
        info["medgemma_access"] = {
            "ok": False,
            "error": type(e).__name__,
            "fix": "accept HAI-DEF terms on the model page, then `hf auth login`",
        }
    info["slake_present"] = all((DATA_RAW / f).exists() for f in ["train.json", "validation.json", "test.json", "extracted/imgs"])
    write_json(ART / "logs" / "environment.json", info)
    for k, v in info.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
