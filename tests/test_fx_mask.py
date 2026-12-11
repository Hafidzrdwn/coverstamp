import numpy as np

from coverstamp.fx.mask import solid_person

HEIGHT, WIDTH = 180, 320


def body_mask() -> np.ndarray:
    mask = np.zeros((HEIGHT, WIDTH), np.float32)
    mask[60:, 110:210] = 1.0
    mask[30:60, 140:180] = 1.0
    return mask


def test_drops_a_blob_that_is_not_part_of_the_person() -> None:
    mask = body_mask()
    mask[10:40, 250:290] = 0.9

    solid = solid_person(mask)

    assert not solid[10:40, 250:290].any()
    assert np.array_equal(solid[30:, 110:210], body_mask()[30:, 110:210])


def test_keeps_the_largest_blob_when_nothing_reaches_the_bottom() -> None:
    mask = np.zeros((HEIGHT, WIDTH), np.float32)
    mask[20:120, 40:140] = 1.0
    mask[20:40, 250:270] = 1.0

    solid = solid_person(mask)

    assert solid[20:120, 40:140].all()
    assert not solid[20:40, 250:270].any()


def test_keeps_every_large_part_that_reaches_the_bottom() -> None:
    mask = body_mask()
    mask[120:, 20:60] = 1.0

    solid = solid_person(mask)

    assert solid[120:, 20:60].all()


def test_drops_a_crumb_at_the_bottom_edge() -> None:
    mask = body_mask()
    mask[176:, 300:304] = 1.0

    solid = solid_person(mask)

    assert not solid[176:, 300:304].any()


def test_fills_small_holes_inside_the_person() -> None:
    mask = body_mask()
    mask[100:106, 150:156] = 0.0

    solid = solid_person(mask)

    assert np.all(solid[100:106, 150:156] == 1.0)


def test_leaves_a_big_gap_inside_the_person_open() -> None:
    mask = body_mask()
    mask[80:140, 130:190] = 0.0

    solid = solid_person(mask)

    assert not solid[90:130, 140:180].any()


def test_keeps_the_soft_edge_of_the_person() -> None:
    mask = body_mask()
    mask[60:, 210:212] = 0.3

    solid = solid_person(mask)

    assert np.allclose(solid[60:, 210:212], 0.3)


def test_empty_mask_stays_empty() -> None:
    solid = solid_person(np.zeros((HEIGHT, WIDTH), np.float32))

    assert solid.shape == (HEIGHT, WIDTH)
    assert solid.dtype == np.float32
    assert not solid.any()
