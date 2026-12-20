"""Run the remaining locked jobs of the final study on all visible GPUs (simple slot scheduler).

Each GPU has 3 slots; a MedGemma 1.5 worker takes 1 slot (~11 GB), a Qwen3-VL-8B worker 2 slots (~20 GB).
Jobs whose dependencies failed are skipped. Merges and the analysis run once their inputs are complete.
Shard counts of runs that had already started are kept (resume is per shard file).

  python scripts/run_queue.py            # logs to artifacts/logs/queue.log and the per-job logs
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv" / "bin" / "python")
LOG = ROOT / "artifacts" / "logs"
SLOTS = 3


def job(name, args, slots=1, deps=(), gpu=True, log=None):
    return {"name": name, "args": args, "slots": slots, "deps": set(deps), "gpu": gpu, "log": log or f"{name}.log"}


def jobs() -> list[dict]:
    J = []
    om = [f"omni_{s}" for s in range(3)]  # started with 3 shards: keep 3
    J += [job(f"omni_{s}", ["scripts/run_final.py", "--dataset", "omni", "--shard", str(s), "--n_shards", "3"],
              log=f"final_omni_{s}.log") for s in range(3)]
    J.append(job("omni_merge", ["scripts/run_final.py", "--dataset", "omni", "--merge"], deps=om, gpu=False, log="final.log"))
    J.append(job("qwen_smoke", ["scripts/run_final.py", "--dataset", "slake_dev", "--vlm", "qwen3vl8b", "--max_images", "2",
                                "--tag", "_smoke"], slots=2, log="final_qwen_smoke.log"))
    qw = [f"qwen_{s}" for s in range(2)]
    J += [job(f"qwen_{s}", ["scripts/run_final.py", "--dataset", "vqarad", "--vlm", "qwen3vl8b", "--shard", str(s),
                            "--n_shards", "2"], slots=2, deps=["qwen_smoke"], log=f"final_vqarad_qwen_{s}.log") for s in range(2)]
    J.append(job("qwen_merge", ["scripts/run_final.py", "--dataset", "vqarad", "--vlm", "qwen3vl8b", "--merge"], deps=qw,
                 gpu=False, log="final.log"))
    er = [f"erasure_{s}" for s in range(6)]
    J += [job(f"erasure_{s}", ["scripts/run_erasure.py", "--shard", str(s), "--n_shards", "6"]) for s in range(6)]
    J.append(job("erasure_analyze", ["scripts/run_erasure.py", "--analyze"], deps=er, gpu=False))
    st = [f"slake_test_{s}" for s in range(6)]
    J += [job(f"slake_test_{s}", ["scripts/run_final.py", "--dataset", "slake_test", "--shard", str(s), "--n_shards", "6"],
              log=f"final_slake_test_{s}.log") for s in range(6)]
    J.append(job("slake_test_merge", ["scripts/run_final.py", "--dataset", "slake_test", "--merge"], deps=st, gpu=False,
                 log="final.log"))
    J.append(job("analyze", ["scripts/analyze_final.py"], deps=["omni_merge", "qwen_merge", "erasure_analyze",
                                                                 "slake_test_merge"], gpu=False, log="analyze_final.log"))
    return J


def say(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG / "queue.log", "a") as f:
        f.write(line + "\n")


def main() -> None:
    import torch

    n_gpu = torch.cuda.device_count()
    free = {g: SLOTS for g in range(n_gpu)}
    todo, running, done, failed = jobs(), {}, set(), set()
    env = {**os.environ, "PYTHONPATH": "src", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    say(f"queue start: {len(todo)} jobs on {n_gpu} GPUs")
    while todo or running:
        for j in list(todo):
            if j["deps"] & failed:
                todo.remove(j)
                failed.add(j["name"])
                say(f"skip {j['name']} (dependency failed)")
                continue
            if not j["deps"] <= done:
                continue
            g = None
            if j["gpu"]:
                cand = [k for k in free if free[k] >= j["slots"]]
                if not cand:
                    continue
                g = max(cand, key=lambda k: free[k])
                free[g] -= j["slots"]
            args = [PY] + j["args"] + (["--gpu", str(g)] if g is not None else [])
            fh = open(LOG / j["log"], "a")
            p = subprocess.Popen(args, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)
            running[j["name"]] = (p, j, g, fh)
            todo.remove(j)
            say(f"start {j['name']} gpu={g} pid={p.pid}")
        for name, (p, j, g, fh) in list(running.items()):
            rc = p.poll()
            if rc is None:
                continue
            fh.close()
            if g is not None:
                free[g] += j["slots"]
            (done if rc == 0 else failed).add(name)
            del running[name]
            say(f"{'done' if rc == 0 else 'FAILED rc=%d' % rc} {name}")
        time.sleep(5)
    say(f"queue end: {len(done)} done, {len(failed)} failed {sorted(failed)}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
