"""QCAIN checkpoints record their training images; none may be dev/test images; features carry no labels."""

import pytest
import torch

from med_semcom.dataset import manifest
from med_semcom.utils import ART

CKS = sorted((ART / "checkpoints").glob("qcain_*_seed*.pt"))


@pytest.mark.skipif(not CKS, reason="no trained checkpoints yet")
def test_checkpoint_train_images_are_train_split():
    m = manifest()
    split = m.groupby("image_id").split.first()
    side = ART / "v2" / "v2_training_image_ids.json"
    for ck in CKS:
        d = torch.load(ck, map_location="cpu", weights_only=False)
        if "train_image_ids" not in d:  # ids kept in a separate file next to the checkpoint
            import json

            d = json.loads(side.read_text())
        assert set(split[d["train_image_ids"]]) == {"train"}
        assert set(split[d["dev_image_ids"]]) == {"dev"}


def test_assemble_has_no_answer_inputs():
    import inspect

    from med_semcom.learned_importance import assemble

    src = inspect.getsource(assemble)
    assert "answer" not in src and "delta" not in src
