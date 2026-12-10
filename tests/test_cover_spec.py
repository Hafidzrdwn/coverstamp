from coverstamp.covers.spec import COVERS, DEFAULT_ORDER

LOOK_NAMES = {
    "passport_vintage",
    "blur_silhouette",
    "sticker_face",
    "paper_collage",
    "ghost_profile",
    "mini_tv_warm",
    "night_blue",
    "red_sidelight",
}


def all_boxes() -> list[tuple[float, float, float, float]]:
    boxes = []
    for spec in COVERS.values():
        boxes += [region.box for region in spec.keep + spec.elements]
        if spec.photo is not None:
            boxes.append(spec.photo)
    return boxes


def test_exactly_eight_covers() -> None:
    assert list(COVERS) == [f"c{i}" for i in range(1, 9)]
    assert all(spec.id == cover_id for cover_id, spec in COVERS.items())


def test_region_boxes_are_normalized() -> None:
    for x0, y0, x1, y1 in all_boxes():
        assert 0.0 <= x0 < x1 <= 1.0
        assert 0.0 <= y0 < y1 <= 1.0


def test_c6_is_mini_tv_with_photo_area() -> None:
    assert COVERS["c6"].content == "mini_tv"
    assert COVERS["c6"].photo is not None
    assert COVERS["c6"].needs_segmentation is False


def test_look_names() -> None:
    assert {spec.look for spec in COVERS.values()} == LOOK_NAMES


def test_default_order_is_permutation() -> None:
    assert sorted(DEFAULT_ORDER) == sorted(COVERS)
    assert DEFAULT_ORDER == ["c1", "c2", "c4", "c8", "c3", "c5", "c6", "c7"]


def test_faces_needed_only_for_c3_and_c4() -> None:
    assert {cid for cid, spec in COVERS.items() if spec.needs_face} == {"c3", "c4"}
    assert len(COVERS["c3"].face_anchors) == 3
    assert len(COVERS["c4"].face_anchors) == 3


def test_plate_modes() -> None:
    assert COVERS["c4"].plate == "solid:#FEFDF9"
    assert COVERS["c6"].plate == "solid:#FFFFFF"
    assert COVERS["c2"].plate == "fill"


def test_overlay_regions() -> None:
    keep_names = {cid: [r.name for r in spec.keep] for cid, spec in COVERS.items() if spec.keep}

    assert keep_names == {"c2": ["pa"], "c3": ["pa"], "c4": ["title"], "c6": ["title", "pa"]}
    assert [r.name for r in COVERS["c4"].elements] == ["eye_strip", "banana", "heart"]


def test_c2_uses_wider_artist_mask() -> None:
    assert COVERS["c2"].params["artist_dilate_frac"] == 0.06


def test_c8_stretches_levels_and_lights_the_head() -> None:
    params = COVERS["c8"].params

    assert params["stretch_percentiles"] == (5.0, 95.0)
    assert params["light_head_frac"] == 0.35
