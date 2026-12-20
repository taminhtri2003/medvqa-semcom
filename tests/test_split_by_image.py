from med_semcom.dataset import manifest


def test_no_image_crosses_splits():
    m = manifest()
    per = m.groupby("image_id").split.nunique()
    assert (per == 1).all()
    assert set(m.split) == {"train", "dev", "test"}


def test_question_ids_unique():
    m = manifest()
    assert m.question_id.is_unique
