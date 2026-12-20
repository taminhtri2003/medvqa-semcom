import pandas as pd
import pytest

from med_semcom.teacher_supervision import TestLabelAccessError, assert_teacher_rows_allowed, label_one_qa
from med_semcom.utils import ART


def test_refuses_test_rows():
    with pytest.raises(TestLabelAccessError):
        assert_teacher_rows_allowed(pd.DataFrame({"split": ["train", "test"]}))


def test_label_one_qa_refuses_test():
    class R:
        split = "test"

    with pytest.raises(TestLabelAccessError):
        label_one_qa(None, R(), [(8, 40)], 4, 4)


def test_existing_teacher_labels_have_no_test_images():
    from med_semcom.dataset import manifest
    from med_semcom.utils import read_jsonl

    m = manifest()
    test_imgs = set(m[m.split == "test"].image_id)
    for p in sorted((ART / "teacher_labels").glob("shard_*.jsonl")):
        rows = read_jsonl(p)
        assert not ({r["image_id"] for r in rows} & test_imgs)
        assert {r["split"] for r in rows} <= {"train", "dev"}
