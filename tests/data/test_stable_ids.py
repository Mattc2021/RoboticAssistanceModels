from data.promotion import make_stable_id


def test_same_input_produces_same_id():
    a = make_stable_id("trk", "session1", "1", "red backpack")
    b = make_stable_id("trk", "session1", "1", "red backpack")
    assert a == b


def test_different_input_produces_different_id():
    a = make_stable_id("trk", "session1", "1", "red backpack")
    b = make_stable_id("trk", "session1", "2", "red backpack")
    c = make_stable_id("trk", "session2", "1", "red backpack")
    d = make_stable_id("trk", "session1", "1", "blue scissors")
    assert len({a, b, c, d}) == 4


def test_prefix_is_preserved():
    assert make_stable_id("neg", "x").startswith("neg_")
    assert make_stable_id("trk", "x").startswith("trk_")
    assert make_stable_id("grd", "x").startswith("grd_")
