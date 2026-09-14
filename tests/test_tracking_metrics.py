from tracking.metrics import box_center, is_identity_switch, normalized_center_jitter


def test_box_center():
    assert box_center((0.0, 0.0, 10.0, 20.0)) == (5.0, 10.0)


def test_jitter_none_when_either_box_missing():
    assert normalized_center_jitter(None, (0.0, 0.0, 10.0, 10.0), image_width=100, image_height=100) is None
    assert normalized_center_jitter((0.0, 0.0, 10.0, 10.0), None, image_width=100, image_height=100) is None


def test_jitter_zero_for_identical_boxes():
    box = (10.0, 10.0, 50.0, 50.0)
    assert normalized_center_jitter(box, box, image_width=100, image_height=100) == 0.0


def test_jitter_scales_with_displacement():
    a = (0.0, 0.0, 10.0, 10.0)  # center (5, 5)
    b = (10.0, 0.0, 20.0, 10.0)  # center (15, 5), moved 10px right
    jitter = normalized_center_jitter(a, b, image_width=100, image_height=100)
    assert jitter == 0.1  # 10px / 100px width


def test_identity_switch_false_for_smooth_motion():
    a = (100.0, 100.0, 150.0, 150.0)
    b = (105.0, 100.0, 155.0, 150.0)  # small shift, high IoU
    assert is_identity_switch(a, b, image_width=640, image_height=480) is False


def test_identity_switch_true_for_large_discontinuous_jump():
    a = (10.0, 10.0, 50.0, 50.0)
    b = (500.0, 400.0, 540.0, 440.0)  # far away, no overlap
    assert is_identity_switch(a, b, image_width=640, image_height=480) is True


def test_identity_switch_false_when_either_box_missing():
    assert is_identity_switch(None, (0.0, 0.0, 10.0, 10.0), image_width=100, image_height=100) is False
