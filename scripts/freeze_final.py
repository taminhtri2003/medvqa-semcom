"""Freeze the final protocol after the SLAKE dev run: select the primary method by the pre-registered rule,
record the config hash and SHA-256 of every model file and of the external manifest.

  python scripts/freeze_final.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
import yaml

from med_semcom.utils import ART, config_hash, load_yaml, sha256_file


def main() -> None:
    proto_p = Path(sys.argv[1] if len(sys.argv) > 1 else "configs/protocol_final.yaml")
    proto = load_yaml(proto_p)
    if proto.get("frozen_config_hash"):
        sys.exit("already frozen")
    cfg = load_yaml(proto["config"])
    dev = pd.read_csv(ART / "metrics" / "final" / proto.get("dev_run", "slake_dev_medgemma") / "per_qa_results.csv")
    cands = proto["candidates_for_primary"]
    acc = {m: float(dev[dev.method == m].correct.mean()) for m in cands}
    best = max(cands, key=lambda m: (round(acc[m], 10), -cands.index(m)))
    files = sorted((ART / "checkpoints").glob("*.pt")) + [ART / "external_manifest.csv", ART / "data_manifest.csv"]
    text = proto_p.read_text()
    text = text.replace("dev_selected_primary: null", f"dev_selected_primary: {best}")
    text = text.replace("frozen_config_hash: null", f"frozen_config_hash: {config_hash(cfg)}")
    text += yaml.safe_dump(
        {
            "dev_pooled_accuracy_of_candidates": {m: round(v, 4) for m, v in acc.items()},
            "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "frozen_files": {f.name: sha256_file(f) for f in files},
        },
        sort_keys=False,
    )
    proto_p.write_text(text)
    print("primary:", best, acc, "hash", config_hash(cfg))


if __name__ == "__main__":
    main()
