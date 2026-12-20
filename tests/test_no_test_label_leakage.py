"""Deployable (non-oracle) sender policies must never read gold boxes/masks or answers."""

import numpy as np
import pytest

import med_semcom.anatomy_localizer as al
import med_semcom.dataset as ds
from med_semcom.evaluation import Sender, SenderConfig
from med_semcom.learned_importance import FeatureTables


def _sender(img, monkeypatch):
    T = FeatureTables(
        region=np.random.default_rng(0).normal(size=(1, 16, 8)),
        glob=np.zeros((1, 8)),
        text=np.random.default_rng(1).normal(size=(1, 8)),
        occ=np.random.default_rng(2).random((1, 16, 3)),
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
    monkeypatch.setattr("med_semcom.evaluation.load_gray", lambda p: img)
    return Sender(cfg, T, models={})


class _QA:
    question_id, image_id, question, answer, answer_type = 70, 7, "Where is the liver?", "SECRET", "OPEN"
    content_type, modality, image_path, split = "Position", "CT", "/nonexistent/source.jpg", "test"


@pytest.mark.parametrize(
    "method",
    [
        "global_jpeg",
        "resize_jpeg",
        "roi_fidelity",
        "random_roi_s0",
        "heuristic_question",
        "heuristic_anatomy",
        "heuristic_anatomy_greedy",
    ],
)
def test_policies_do_not_touch_gold(method, synth_image, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("gold annotation accessed")

    monkeypatch.setattr(ds, "load_boxes", boom)
    monkeypatch.setattr(al, "load_boxes", boom)
    monkeypatch.setattr("med_semcom.evaluation.occupancy_targets", boom)
    s = _sender(synth_image, monkeypatch)
    qa = _QA()
    cr, _ = s.encode(qa, method, 0.3)
    assert cr.feasible


def test_oracle_is_the_only_gold_reader(synth_image, monkeypatch):
    called = {}
    monkeypatch.setattr("med_semcom.evaluation.occupancy_targets", lambda *a, **k: called.setdefault("y", np.ones((16, 3))))
    s = _sender(synth_image, monkeypatch)
    s.encode(_QA(), "oracle_anatomy", 0.3)
    assert "y" in called
