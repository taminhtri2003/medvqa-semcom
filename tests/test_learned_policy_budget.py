import numpy as np

from med_semcom.evaluation import Sender, SenderConfig
from med_semcom.learned_importance import QCAIN, FeatureTables


def test_learned_policy_respects_budget(synth_image, monkeypatch):
    rng = np.random.default_rng(0)
    T = FeatureTables(
        region=rng.normal(size=(1, 16, 512)).astype(np.float32),
        glob=np.zeros((1, 512), np.float32),
        text=rng.normal(size=(1, 512)).astype(np.float32),
        occ=rng.random((1, 16, 3)).astype(np.float32),
        img_index={7: 0},
        q_index={70: 0},
        vocab=["Liver", "Spleen", "Heart"],
    )
    cfg = SenderConfig(
        bases=[(8, 40), (4, 40)],
        grid=(4, 4),
        action_quality={"low": (2, 50), "medium": (1, 50), "high": (1, 85)},
        alpha=0.6,
        tau=0.05,
        beta=0.5,
        anat_floor=0.2,
        target_scale=10.0,
    )
    monkeypatch.setattr("med_semcom.evaluation.load_gray", lambda p: synth_image)
    s = Sender(cfg, T, {"anatomy": [QCAIN(n_labels=3).eval()], "question": [QCAIN(n_labels=3).eval()]})

    class QA:
        question_id, image_id, question, image_path = 70, 7, "Is the liver normal?", "/x"

    for r in (0.15, 0.2, 0.3, 0.45):
        for meth in ("learned_anatomy", "learned_question", "learned_anatomy_greedy"):
            cr, info = s.encode(QA(), meth, r)
            assert cr.feasible and cr.nbytes <= info["budget_bytes"]
