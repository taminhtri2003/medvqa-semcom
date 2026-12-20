"""Write artifacts/metrics/interim_snapshot.json: progress of running stages, from logged files only."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd  # noqa: E402

from med_semcom.utils import ART, read_json, read_jsonl, write_json  # noqa: E402

rows = [r for p in sorted((ART / "teacher_labels").glob("shard_*.jsonl")) for r in read_jsonl(p)]
df = pd.DataFrame(rows)
n = df.groupby("question_id").size()
df = df[df.question_id.isin(n[n == n.max()].index)]
first = df.groupby(["question_id", "base_scale"]).first().reset_index()
pilot = read_json(ART / "metrics" / "importance_training_pilot.json")
snap = {
    "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "teacher": {"qa_done": int(df.question_id.nunique()), "qa_planned": 1415, "rows": int(len(df)),
                "images": int(df.image_id.nunique()), "splits": df.groupby("split").question_id.nunique().to_dict(),
                "frac_delta_positive": float((df.delta > 0).mean()),
                "mean_delta_by_base": df.groupby("base_scale").delta.mean().round(4).to_dict(),
                "mean_Lbase_minus_Lfull_by_base": (first.L_base - first.L_full).groupby(first.base_scale).mean().round(4).to_dict()},
    "pilot_training": {"n_train_qa": pilot["n_train_qa"], "n_dev_qa": pilot["n_dev_qa"],
                       "learned": {v: pilot["variants"][v]["0"]["dev"] for v in pilot["variants"]},
                       "n_params": pilot["variants"]["anatomy"]["0"]["n_params"],
                       "heuristics": pilot["heuristics_dev"]},
}
write_json(ART / "metrics" / "interim_snapshot.json", snap)
print(snap["teacher"], {k: round(v["spearman_mean"], 3) for k, v in snap["pilot_training"]["learned"].items()})
