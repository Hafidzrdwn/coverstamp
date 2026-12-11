from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Region:
    name: str
    box: Box


@dataclass(frozen=True)
class CoverSpec:
    id: str
    file: str
    look: str
    content: Literal["window", "mini_tv"] = "window"
    plate: str = "fill"
    keep: tuple[Region, ...] = ()
    elements: tuple[Region, ...] = ()
    photo: Box | None = None
    needs_segmentation: bool = True
    needs_face: bool = False
    face_anchors: tuple[tuple[float, float], ...] | None = None
    params: Mapping[str, Any] = field(default_factory=dict)


COVERS: dict[str, CoverSpec] = {
    "c1": CoverSpec(
        id="c1",
        file="c1.png",
        look="passport_vintage",
        params={
            "transfer_strength": 1.0,
            "contrast": 1.5,
            "process_long_side": 320,
            "blur_px": 0.8,
            "grain_sigma": 3.0,
            "feather_frac": 0.015,
        },
    ),
    "c2": CoverSpec(
        id="c2",
        file="c2.jpg",
        look="blur_silhouette",
        keep=(Region("pa", (0.0417, 0.8417, 0.2283, 0.9608)),),
        params={
            "artist_dilate_frac": 0.06,
            "silhouette_fallback": "#0B0A05",
            "feather_frac": 0.025,
            "alpha_gain": 1.15,
            "grain_sigma": 9.0,
            "grain_min_alpha": 0.02,
        },
    ),
    "c3": CoverSpec(
        id="c3",
        file="c3.jpg",
        look="sticker_face",
        keep=(Region("pa", (0.8675, 0.9133, 0.9808, 0.9842)),),
        needs_face=True,
        face_anchors=((0.429, 0.235), (0.513, 0.254), (0.492, 0.408)),
        params={
            "transfer_strength": 0.5,
            "feather_frac": 0.006,
            "include_tongue_letters": False,
            "face_expand": 1.4,
            "sticker_max_radius": 0.92,
            "sticker_scale": 1.25,
            "sticker_gap": 0.03,
        },
    ),
    "c4": CoverSpec(
        id="c4",
        file="c4.jpg",
        look="paper_collage",
        plate="solid:#FEFDF9",
        keep=(Region("title", (0.7632, 0.0474, 0.9579, 0.1053)),),
        elements=(
            Region("eye_strip", (0.4463, 0.2068, 0.6042, 0.2737)),
            Region("banana", (0.4026, 0.2237, 0.4342, 0.2800)),
            Region("heart", (0.5516, 0.4658, 0.6447, 0.5947)),
        ),
        needs_face=True,
        face_anchors=((0.4947, 0.2421), (0.5658, 0.2421), (0.5184, 0.3421)),
        params={
            "paper_hex": "#FBF9F4",
            "mask_threshold": 0.5,
            "paper_dilate_frac": 0.008,
            "body_inset_frac": 0.004,
            "print_noise_sigma": 10.0,
            "contrast": 1.10,
        },
    ),
    "c5": CoverSpec(
        id="c5",
        file="c5.jpg",
        look="ghost_profile",
        params={
            "transfer_strength": 0.9,
            "darken": 0.75,
            "feather_frac": 0.008,
            "trail_decay": 0.90,
            "trail_blur_frac": 0.04,
            "trail_max_alpha": 0.55,
        },
    ),
    "c6": CoverSpec(
        id="c6",
        file="c6.jpg",
        look="mini_tv_warm",
        content="mini_tv",
        plate="solid:#FFFFFF",
        keep=(
            Region("title", (0.3370, 0.0408, 0.6644, 0.1318)),
            Region("pa", (0.4497, 0.8967, 0.5516, 0.9592)),
        ),
        photo=(0.2595, 0.1399, 0.7405, 0.8601),
        needs_segmentation=False,
        params={"transfer_strength": 0.6},
    ),
    "c7": CoverSpec(
        id="c7",
        file="c7.jpg",
        look="night_blue",
        params={
            "dark_hex": "#1B2A9E",
            "light_hex": "#DCE6FF",
            "brightness": 1.25,
            "motion_blur_frac": 0.025,
            "lag": 0.35,
            "blur_px": 1.2,
            "grain_sigma": 8.0,
        },
    ),
    "c8": CoverSpec(
        id="c8",
        file="c8.jpg",
        look="red_sidelight",
        params={
            "dark_hex": "#0B0909",
            "light_hex": "#DE2127",
            "gamma": 1.4,
            "stretch_percentiles": (5.0, 95.0),
            "light_head_frac": 0.35,
            "light_falloff_end": 0.65,
            "light_min": 0.15,
            "feather_frac": 0.008,
            "grain_sigma": 2.5,
        },
    ),
}

DEFAULT_ORDER = ["c1", "c2", "c4", "c8", "c3", "c5", "c6", "c7"]
