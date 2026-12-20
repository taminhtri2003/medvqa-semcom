"""Freeze the v2 protocol after the DEV check: records the dev-selected primary method (rule in protocol_v2.yaml),
the hash of configs/final_v2.yaml and SHA-256 of every deployed v2 artifact (checkpoints + calibration)."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import yaml  # noqa: E402

from med_semcom.utils import ART, config_hash, load_yaml, read_json, sha256_file  # noqa: E402

p = Path("configs/protocol_v2.yaml")
proto = yaml.safe_load(p.read_text())
assert proto["frozen_config_hash"] is None, "already frozen"
s = read_json(ART / "metrics" / "summary_v2_dev.json")
cands = proto["candidates_for_primary"]
scores = {c: s["acc"][c]["pooled"] for c in cands}
best = max(cands, key=lambda c: (scores[c], -cands.index(c)))
h = config_hash(load_yaml(proto["config"]))
txt = p.read_text().replace("dev_selected_primary: null", f"dev_selected_primary: {best}")
txt = txt.replace("frozen_config_hash: null", f"frozen_config_hash: {h}")
files = sorted(list((ART / "checkpoints").glob("qcain_anatomy_seed*.pt")) + list((ART / "checkpoints").glob("qcain_dfl_anatomy_seed*.pt"))
               + list((ART / "checkpoints").glob("basehead_seed*.pt")) + [ART / "v2" / "calibration.json"])
txt += (f"dev_pooled_accuracy_of_candidates: {{{', '.join(f'{k}: {v:.4f}' for k, v in scores.items())}}}\n"
        f"frozen_at: '{time.strftime('%Y-%m-%dT%H:%M:%S%z')}'\nfrozen_files:\n" + "".join(f"  {f.name}: {sha256_file(f)}\n" for f in files))
p.write_text(txt)
print("frozen", h, "primary", best, scores)
