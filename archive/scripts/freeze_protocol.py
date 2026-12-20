"""Freeze configs/final.yaml for the test run: writes its hash + timestamp into protocol_preregistered.yaml."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from med_semcom.utils import config_hash, load_yaml, sha256_file  # noqa: E402

h = config_hash(load_yaml("configs/final.yaml"))
p = Path("configs/protocol_preregistered.yaml")
txt = p.read_text().replace("frozen_config_hash: null", f"frozen_config_hash: {h}")
ck = sorted(Path("artifacts/checkpoints").glob("qcain_*_seed*.pt"))
txt += f"frozen_at: '{time.strftime('%Y-%m-%dT%H:%M:%S%z')}'\nfrozen_checkpoints:\n" + "".join(
    f"  {c.name}: {sha256_file(c)}\n" for c in ck)
p.write_text(txt)
print("frozen", h)
