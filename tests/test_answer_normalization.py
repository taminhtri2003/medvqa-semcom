from med_semcom.metrics import is_correct, normalize_answer


def test_normalize():
    assert normalize_answer("T2-weighted.") == "t2"
    assert normalize_answer("  The Liver. ") == "liver"
    assert normalize_answer("X-Ray") == "xray"
    assert normalize_answer("two") == "2"


def test_closed():
    assert is_correct("Yes.", "Yes", "CLOSED")
    assert not is_correct("No, it does not.", "Yes", "CLOSED")


def test_open_lists_order_insensitive():
    assert is_correct("Liver, Spleen", "Spleen, Liver", "OPEN")
    assert not is_correct("Liver", "Spleen, Liver", "OPEN")
