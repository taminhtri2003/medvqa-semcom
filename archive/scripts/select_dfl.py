"""Select the P4 decision-focused variant by DEV realized utility of its 3-seed ensemble (no test data) and install
it as artifacts/checkpoints/qcain_dfl_anatomy_seed{s}.pt. Writes artifacts/v2/dfl_selected.json."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from med_semcom.utils import ART, read_json, sha256_file, write_json  # noqa: E402

V2 = ART / "v2"
cands = {"_scratch": V2 / "dfl_training_scratch.json", "_w1": V2 / "dfl_training_w1.json", "_w03": V2 / "dfl_training_w03.json"}
res = {k: read_json(p) for k, p in cands.items() if p.exists()}
best = max(res, key=lambda k: res[k]["dev_dfl_ensemble_realized"])
for s in (0, 1, 2):
    shutil.copy(ART / "checkpoints" / f"qcain_dfl{best}_anatomy_seed{s}.pt", ART / "checkpoints" / f"qcain_dfl_anatomy_seed{s}.pt")
out = {"selected": best, "rule": "max DEV realized single-label utility of the 3-seed ensemble (greedy oracle, 4 budget ratios)",
       "candidates": {k: {"dev_realized": v["dev_dfl_ensemble_realized"], "mu": v["mu"], "warm": v.get("warm_start_v1", False),
                          "lr": v["cfg"]["lr"], "dev_spearman": v["dev_dfl_ensemble_rank"]["spearman_mean"]} for k, v in res.items()},
       "dev_dfl_ensemble_realized": res[best]["dev_dfl_ensemble_realized"],
       "dev_v1_ensemble_realized": res[best]["dev_v1_ensemble_realized"], "dev_oracle_realized": res[best]["dev_oracle_realized"],
       "dev_v1_single_seed_realized": res[best].get("dev_v1_single_seed_realized"),
       "installed_sha256": {s: sha256_file(ART / "checkpoints" / f"qcain_dfl_anatomy_seed{s}.pt") for s in (0, 1, 2)}}
write_json(V2 / "dfl_selected.json", out)
print(out)
