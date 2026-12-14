# built-in dependencies
import secrets
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

# 3rd party dependencies
import numpy as np
from numpy.typing import NDArray

# project dependencies
from deepface.commons.challenge_utils import read_challenge_token, sign_challenge
from deepface.commons.logger import Logger
from deepface.models.Detector import FacialAreaRegion
from deepface.modules import detection, modeling

logger = Logger()


# The screen is the only light source in this challenge, so the colors must be saturated
# enough to dominate the face. Peak values are kept below 255 on purpose: a fully saturated
# primary clips the camera's dominant channel, and a clipped channel carries no chromaticity.
COLOR_PALETTE: Dict[str, Tuple[int, int, int]] = {
    "red": (220, 35, 35),
    "green": (35, 220, 35),
    "blue": (35, 35, 220),
    "yellow": (220, 220, 35),
    "cyan": (35, 220, 220),
    "magenta": (220, 35, 220),
}

# A neutral phase anchors the chromaticity mean, so the hue phases are measured against it.
NEUTRAL_COLOR: Tuple[str, Tuple[int, int, int]] = ("white", (235, 235, 235))

# A phase whose displayed color is closer to neutral than this carries no usable direction.
NEUTRAL_CHROMATICITY_SPREAD = 0.10

# Thresholds are starting points, not calibrated values. Collect real and spoof samples in
# your own deployment and retune them here before trusting is_real in production.
LIVENESS_THRESHOLDS: Dict[str, float] = {
    "chroma_agreement": 0.30,
    "chroma_swing": 0.10,
    "dominant_agreement": 0.50,
    "score": 0.50,
}

SCORE_WEIGHTS: Dict[str, float] = {
    "chroma_agreement": 0.45,
    "chroma_swing": 0.35,
    "dominant_agreement": 0.20,
}

# chroma_swing value that saturates the swing sub-score at 1.0
SWING_REFERENCE = 0.40

DEFAULT_FRAMES_PER_PHASE = 5
DEFAULT_CHALLENGE_TTL = 180

# stamped into the signed payload so a motion token cannot be presented to this verifier
CHALLENGE_KIND = "flash"

# fasnet is a per image classifier, so the passive signal is summarized over a handful of
# frames spread across the challenge instead of over every uploaded frame
DEFAULT_ANTISPOOF_FRAMES = 3


def build_color_sequence(
    num_phases: int = 6,
    rng: Optional[Any] = None,
) -> List[Tuple[str, Tuple[int, int, int]]]:
    """
    Build a color sequence for a liveness challenge: one neutral phase plus distinct hues,
    shuffled so that the order carries no information an attacker could pre-record against.

    Args:
        num_phases (int): total number of phases, neutral phase included. At least 3.
        rng (random.Random or None): source of randomness. Defaults to a fresh instance.

    Returns:
        sequence (List[Tuple[str, Tuple[int, int, int]]]): (color name, rgb) per phase.
    """
    if num_phases < 3:
        raise ValueError(f"num_phases must be at least 3, but it is {num_phases}.")

    source = rng if rng is not None else secrets.SystemRandom()
    hue_names = list(COLOR_PALETTE.keys())
    if num_phases - 1 > len(hue_names):
        raise ValueError(
            f"num_phases {num_phases} needs more hues than the palette offers "
            f"({len(hue_names)} hues plus the neutral phase)."
        )

    source.shuffle(hue_names)
    hues = [(name, COLOR_PALETTE[name]) for name in hue_names[: num_phases - 1]]
    sequence = [NEUTRAL_COLOR] + hues
    source.shuffle(sequence)
    return sequence


def issue_challenge(
    secret: str,
    num_phases: int = 6,
    ttl_seconds: int = DEFAULT_CHALLENGE_TTL,
    frames_per_phase: int = DEFAULT_FRAMES_PER_PHASE,
) -> Dict[str, Any]:
    """
    Issue a signed, time limited liveness challenge.

    The signature is what makes this stateless: any worker holding the secret can verify the
    token, so the challenge does not depend on server side session state.

    Args:
        secret (str): hmac key. Must be shared by every worker that verifies challenges.
        num_phases (int): number of color phases in the sequence.
        ttl_seconds (int): how long the challenge stays valid.
        frames_per_phase (int): how many frames the client should capture per phase.

    Returns:
        challenge (Dict[str, Any]): dict with 'challenge' (the token to hand back),
            'colors', 'frames_per_phase' and 'expires_at'.
    """
    sequence = build_color_sequence(num_phases=num_phases)
    issued_at = time.time()
    payload = {
        "k": CHALLENGE_KIND,
        "c": [[int(channel) for channel in color] for _, color in sequence],
        "iat": issued_at,
        "exp": issued_at + ttl_seconds,
    }
    return {
        "challenge": sign_challenge(secret, payload),
        "kind": CHALLENGE_KIND,
        "colors": [{"name": name, "rgb": list(color)} for name, color in sequence],
        "frames_per_phase": frames_per_phase,
        "expires_at": payload["exp"],
    }


def read_challenge(secret: str, token: str) -> List[Tuple[str, Tuple[int, int, int]]]:
    """
    Verify a challenge token and recover the color sequence it committed to.

    A motion challenge token is rejected here rather than read as an empty color sequence, so
    the two kinds cannot be swapped for one another.

    Args:
        secret (str): hmac key used when the challenge was issued.
        token (str): the 'challenge' string returned by issue_challenge.

    Returns:
        sequence (List[Tuple[str, Tuple[int, int, int]]]): (color name, rgb) per phase.
    """
    payload = read_challenge_token(secret, token)
    _require_kind(payload, CHALLENGE_KIND)

    sequence: List[Tuple[str, Tuple[int, int, int]]] = []
    for color in payload["c"]:
        rgb = tuple(int(channel) for channel in color)
        if len(rgb) != 3 or any(channel < 0 or channel > 255 for channel in rgb):
            raise ValueError(f"Liveness challenge carries an out of range color: {color}")
        sequence.append((_color_name(rgb), rgb))
    return sequence


def _require_kind(payload: Dict[str, Any], kind: str) -> None:
    """Reject a token that was signed for the other liveness challenge kind."""
    if payload.get("k") != kind:
        raise ValueError(f"Liveness challenge is not a '{kind}' challenge.")


# pylint: disable=too-many-positional-arguments
def analyze_flash_liveness(
    phase_frames: Sequence[Sequence[NDArray[Any]]],
    colors: Sequence[Tuple[int, int, int]],
    detector_backend: str = "opencv",
    min_frames_per_phase: int = 2,
    min_face_size: int = 80,
    thresholds: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Decide whether a face is live by checking that its skin reflects a known color sequence.

    The client displays `colors` on the screen while the camera records `phase_frames`. A real
    face is lit by that screen, so its skin chromaticity tracks the displayed colors. A photo,
    a printout or a phone screen replaying a video keeps its own color and does not track.

    Args:
        phase_frames (Sequence[Sequence[np.ndarray]]): BGR frames grouped by phase, so
            phase_frames[i] holds every frame captured while `colors[i]` was on screen.
        colors (Sequence[Tuple[int, int, int]]): rgb displayed at each phase.
        detector_backend (str): face detector used to locate the face in every frame.
        min_frames_per_phase (int): a phase needs this many frames with a detected face to
            contribute. Phases below it are dropped from the analysis.
        min_face_size (int): smallest acceptable face box in pixels. Smaller faces give
            unstable skin samples and are dropped.
        thresholds (Dict[str, float] or None): overrides for LIVENESS_THRESHOLDS.

    Returns:
        result (Dict[str, Any]): dict with 'is_real', 'score', 'signals', 'reject_reason'
            and a 'phases' breakdown of what was measured.
    """
    if len(colors) != len(phase_frames):
        raise ValueError(
            f"Got {len(colors)} colors but {len(phase_frames)} frame groups - "
            "exactly one group per color is required."
        )
    if len(colors) < 2:
        raise ValueError(f"Liveness analysis needs at least 2 color phases, but got {len(colors)}.")

    thr = {**LIVENESS_THRESHOLDS, **(thresholds or {})}

    # 先把每帧转到真能检出脸的朝向，再进入测量；旋转帧直接送进去会一律检不出脸
    phase_frames = [
        [_oriented_for_detection(frame, detector_backend, min_face_size) for frame in group]
        for group in phase_frames
    ]

    phase_results, usable_phases = _measure_phases(
        phase_frames=phase_frames,
        colors=colors,
        detector_backend=detector_backend,
        min_frames_per_phase=min_frames_per_phase,
        min_face_size=min_face_size,
    )

    reject_reason: Optional[str] = None
    signals = {"chroma_agreement": 0.0, "chroma_swing": 0.0, "dominant_agreement": 0.0}
    score = 0.0

    if len(usable_phases) < 3:
        reject_reason = "not_enough_phases"
    else:
        displayed_colors = np.array([list(phase["color"]) for phase in usable_phases])
        signals = _compute_signals(
            skin_rgb=np.array([phase["skin_rgb"] for phase in usable_phases], dtype=np.float64),
            displayed_colors=displayed_colors.astype(np.float64),
        )
        score = _fuse_score(signals)
        if signals["chroma_swing"] < thr["chroma_swing"]:
            reject_reason = "no_chromatic_response"
        elif signals["chroma_agreement"] < thr["chroma_agreement"]:
            reject_reason = "skin_does_not_track_screen"
        elif score < thr["score"]:
            reject_reason = "low_liveness_score"

    is_real = reject_reason is None
    result = {
        "is_real": is_real,
        "score": round(score, 4),
        "signals": {key: round(value, 4) for key, value in signals.items()},
        "reject_reason": reject_reason,
        "detector_backend": detector_backend,
        "phases_used": len(usable_phases),
        "phases": phase_results,
    }

    if is_real is False:
        logger.info(f"Liveness check rejected the face: {reject_reason} (score {score:.3f})")
    return result


def analyze_antispoofing(
    phase_frames: Sequence[Sequence[NDArray[Any]]],
    detector_backend: str = "opencv",
    max_frames: int = DEFAULT_ANTISPOOF_FRAMES,
    min_face_size: int = 80,
) -> Dict[str, Any]:
    """
    Run the repo's FasNet passive anti spoofing model over a few of the uploaded frames and
    report its verdict on its own.

    This is deliberately a second, independent signal and is never mixed into the reflection
    score. FasNet judges whether a face looks natural under its own lighting, while
    analyze_flash_liveness judges whether the skin tracks the screen; the two can disagree,
    because a face lit by saturated screen colors looks unnatural to FasNet even though it
    proves a live three dimensional face. The caller decides how to weigh them.

    Args:
        phase_frames (Sequence[Sequence[np.ndarray]]): bgr frames grouped by phase.
        detector_backend (str): face detector used to locate the face in a frame.
        max_frames (int): how many frames fasnet runs over, spread across the phases.
        min_face_size (int): smallest acceptable face box in pixels.

    Returns:
        result (Dict[str, Any]): dict with 'is_real' (majority of the analyzed frames),
            'antispoof_score' (mean per frame score), 'frames_analyzed', 'frames_real' and
            'frames', one entry per analyzed frame with its own verdict and score.
    """
    samples = _sample_frames_for_antispoofing(
        phase_frames=phase_frames,
        detector_backend=detector_backend,
        max_frames=max_frames,
        min_face_size=min_face_size,
    )
    if len(samples) == 0:
        return {
            "is_real": False,
            "antispoof_score": 0.0,
            "frames_analyzed": 0,
            "frames_real": 0,
            "frames": [],
        }

    model = modeling.build_model(task="spoofing", model_name="Fasnet")
    scores: List[float] = []
    frames: List[Dict[str, Any]] = []
    frames_real = 0
    for frame, (_region, x, y, w, h) in samples:
        is_real, score = model.analyze(img=frame, facial_area=(x, y, w, h))
        scores.append(float(score))
        frames.append({"is_real": bool(is_real), "score": round(float(score), 4)})
        frames_real += 1 if is_real else 0

    return {
        "is_real": frames_real * 2 >= len(samples),
        "antispoof_score": round(float(np.mean(scores)), 4),
        "frames_analyzed": len(samples),
        "frames_real": frames_real,
        "frames": frames,
    }


def _sample_frames_for_antispoofing(
    phase_frames: Sequence[Sequence[NDArray[Any]]],
    detector_backend: str,
    max_frames: int,
    min_face_size: int,
) -> List[Tuple[NDArray[Any], Tuple[FacialAreaRegion, int, int, int, int]]]:
    """
    Pick up to max_frames frames spread evenly across the phases, each with the face region
    detected in it, so that fasnet sees the face at different moments of the challenge.

    Returns:
        samples (List): (frame, (facial area, x, y, w, h)) per chosen phase.
    """
    num_phases = len(phase_frames)
    if num_phases == 0 or max_frames <= 0:
        return []

    if max_frames >= num_phases or max_frames <= 1:
        chosen = list(range(num_phases))[:max_frames]
    else:
        chosen = [round(i * (num_phases - 1) / (max_frames - 1)) for i in range(max_frames)]

    samples = []
    for phase_index in chosen:
        for frame in phase_frames[phase_index]:
            found = _largest_face_region(
                frame, detector_backend=detector_backend, min_face_size=min_face_size
            )
            if found is not None:
                samples.append((frame, found))
                break
    return samples


def _measure_phases(
    phase_frames: Sequence[Sequence[NDArray[Any]]],
    colors: Sequence[Tuple[int, int, int]],
    detector_backend: str,
    min_frames_per_phase: int,
    min_face_size: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Measure the skin color of every phase and split the phases into usable and dropped ones.

    Returns:
        (all_phases, usable_phases): every phase with its measurement, and the subset that
            reached min_frames_per_phase samples.
    """
    all_phases: List[Dict[str, Any]] = []
    usable_phases: List[Dict[str, Any]] = []

    for color, frames in zip(colors, phase_frames):
        samples: List[List[float]] = []
        clipped_ratio = 0.0
        for frame in frames:
            measurement = _measure_skin(
                frame, detector_backend=detector_backend, min_face_size=min_face_size
            )
            if measurement is None:
                continue
            skin_rgb, frame_clipped_ratio = measurement
            samples.append(skin_rgb)
            clipped_ratio = max(clipped_ratio, frame_clipped_ratio)

        phase: Dict[str, Any] = {
            "color_name": _color_name(color),
            "color": list(color),
            "frames_received": len(frames),
            "frames_used": len(samples),
            "clipped_ratio": round(clipped_ratio, 4),
            "skin_rgb": None,
            "skin_chromaticity": None,
        }

        if len(samples) >= min_frames_per_phase:
            # median rather than mean: a frame where the person moved mid-phase would
            # otherwise drag the whole phase off
            skin_rgb = np.median(np.array(samples, dtype=np.float64), axis=0)
            phase["skin_rgb"] = [round(float(value), 2) for value in skin_rgb]
            phase["skin_chromaticity"] = [
                round(float(value), 4) for value in _chromaticity(skin_rgb)
            ]
            usable_phases.append({"skin_rgb": skin_rgb, "color": tuple(color)})

        all_phases.append(phase)

    return all_phases, usable_phases


def _oriented_for_detection(
    frame: NDArray[Any],
    detector_backend: str,
    min_face_size: int,
) -> NDArray[Any]:
    """
    Return the frame in whichever rotation actually contains a detectable face.

    Some phones hand the onCameraFrame buffer over in sensor orientation, so the face the user
    sees upright in the preview lands sideways (or upside down) in the raw frame. Haar-style
    detectors are orientation sensitive and return nothing for a rotated face, which surfaces as
    not_enough_phases even though the preview looks perfectly fine. Try the frame as-is first and
    only then the three quarter turns, so the common upright case costs a single detection.
    Color is rotation invariant, so skin and chromaticity measurements stay valid on the turned
    frame.
    """
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        return frame
    for quarter in range(4):
        candidate = frame if quarter == 0 else np.ascontiguousarray(np.rot90(frame, quarter))
        if (
            _largest_face_region(
                candidate, detector_backend=detector_backend, min_face_size=min_face_size
            )
            is not None
        ):
            return candidate
    return frame


def _largest_face_region(
    frame: NDArray[Any],
    detector_backend: str,
    min_face_size: int,
) -> Optional[Tuple[FacialAreaRegion, int, int, int, int]]:
    """
    Find the biggest face in a frame and clip its box to the frame.

    Returns:
        found (Tuple or None): (facial area, x, y, width, height), or None when the frame
            holds no face at least min_face_size wide and tall.
    """
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        return None

    faces = detection.detect_faces(detector_backend=detector_backend, img=frame, align=False)
    if len(faces) == 0:
        return None

    region = max(faces, key=lambda face: face.facial_area.w * face.facial_area.h).facial_area
    x0 = max(0, int(region.x))
    y0 = max(0, int(region.y))
    x1 = min(frame.shape[1], int(region.x) + int(region.w))
    y1 = min(frame.shape[0], int(region.y) + int(region.h))
    if x1 - x0 < min_face_size or y1 - y0 < min_face_size:
        return None
    return region, x0, y0, x1 - x0, y1 - y0


def _measure_skin(
    frame: NDArray[Any],
    detector_backend: str,
    min_face_size: int,
) -> Optional[Tuple[List[float], float]]:
    """
    Sample the forehead and both cheeks of the largest face in a frame.

    Returns:
        measurement (Tuple or None): (mean rgb, clipped ratio), or None when the frame has
            no usable face.
    """
    found = _largest_face_region(
        frame, detector_backend=detector_backend, min_face_size=min_face_size
    )
    if found is None:
        return None
    region, x0, y0, w, h = found

    patches = _skin_patches(
        x=x0, y=y0, w=w, h=h, left_eye=region.left_eye, right_eye=region.right_eye
    )

    channels: List[List[float]] = []
    clipped_pixels = 0
    total_pixels = 0
    for px, py, pw, ph in patches:
        patch = frame[py : py + ph, px : px + pw].astype(np.float64)
        if patch.size == 0:
            continue
        channels.append(patch.reshape(-1, 3).mean(axis=0).tolist())
        clipped_pixels += int(np.all(patch >= 254, axis=2).sum())
        total_pixels += patch.shape[0] * patch.shape[1]

    if not channels:
        return None

    # detected faces come in bgr, the color sequence is expressed in rgb
    skin_bgr = np.mean(np.array(channels), axis=0)
    clipped_ratio = clipped_pixels / total_pixels if total_pixels else 0.0

    return skin_bgr[::-1].tolist(), clipped_ratio


def _skin_patches(
    x: int,
    y: int,
    w: int,
    h: int,
    left_eye: Optional[Tuple[int, int]],
    right_eye: Optional[Tuple[int, int]],
) -> List[Tuple[int, int, int, int]]:
    """
    Place forehead and cheek patches inside a face box, anchored on the eye line when the
    detector reports eyes so that patches stay clear of the eyes, nose and mouth.

    Returns:
        patches (List[Tuple[int, int, int, int]]): (x, y, width, height) per patch.
    """
    if left_eye is not None and right_eye is not None:
        eye_line = (left_eye[1] + right_eye[1]) / 2
    else:
        # detectors usually frame a face with the eyes about a third of the way down
        eye_line = y + h / 3
    eye_line = min(max(eye_line, y + h * 0.15), y + h * 0.6)

    forehead_cy = int(y + 0.5 * (eye_line - y))
    cheek_cy = int(eye_line + 0.42 * (y + h - eye_line))
    patches = [
        # forehead sits between the top of the box and the eye line, cheeks between the eye
        # line and the chin, so that patches stay clear of the eyes, nose and mouth
        (int(x + 0.33 * w), forehead_cy, int(0.34 * w), int(0.14 * h)),
        (int(x + 0.16 * w), cheek_cy, int(0.16 * w), int(0.16 * h)),
        (int(x + 0.68 * w), cheek_cy, int(0.16 * w), int(0.16 * h)),
    ]

    clipped: List[Tuple[int, int, int, int]] = []
    for px, py, pw, ph in patches:
        px = min(max(px, x), x + w - 1)
        py = min(max(py, y), y + h - 1)
        pw = min(pw, x + w - px)
        ph = min(ph, y + h - py)
        if pw >= 4 and ph >= 4:
            clipped.append((px, py, pw, ph))
    return clipped


def _compute_signals(
    skin_rgb: NDArray[Any],
    displayed_colors: NDArray[Any],
) -> Dict[str, float]:
    """
    Turn per phase skin and displayed colors into the three liveness signals.

    Returns:
        signals (Dict[str, float]): chroma_agreement, chroma_swing and dominant_agreement.
    """
    return {
        "chroma_agreement": _chroma_agreement(
            skin_chroma=_to_chromaticity(skin_rgb),
            displayed_chroma=_to_chromaticity(displayed_colors),
        ),
        "chroma_swing": _chroma_swing(skin_rgb),
        "dominant_agreement": _dominant_agreement(skin_rgb, displayed_colors),
    }


def _chroma_agreement(skin_chroma: NDArray[Any], displayed_chroma: NDArray[Any]) -> float:
    """
    Mean correlation between how each channel of the displayed color moves and how the same
    channel of the skin moves, after centering both per channel. A face lit by the screen has
    skin and screen rising and falling together; a static face does not move at all.
    """
    skin_dev = skin_chroma - skin_chroma.mean(axis=0)
    display_dev = displayed_chroma - displayed_chroma.mean(axis=0)

    skin_scale = np.where(skin_dev.std(axis=0) > 1e-4, skin_dev.std(axis=0), 1.0)
    display_scale = np.where(display_dev.std(axis=0) > 1e-4, display_dev.std(axis=0), 1.0)

    return float(np.mean((display_dev / display_scale) * (skin_dev / skin_scale)))


def _chroma_swing(skin_rgb: NDArray[Any]) -> float:
    """
    Mean relative spread of each skin channel across phases. Screen replay attacks and still
    photos score near zero here because their face color is pinned by their own light source.
    """
    mean = skin_rgb.mean(axis=0)
    spread = (skin_rgb.max(axis=0) - skin_rgb.min(axis=0)) / np.maximum(mean, 1e-6)
    return float(spread.mean())


def _dominant_agreement(skin_rgb: NDArray[Any], displayed_colors: NDArray[Any]) -> float:
    """
    Fraction of chromatic phases where the skin's dominant channel matches the displayed
    color's dominant channel. Neutral phases are skipped because they have no dominant one.
    """
    displayed_spread = (displayed_colors.max(axis=1) - displayed_colors.min(axis=1)) / np.maximum(
        displayed_colors.sum(axis=1), 1e-6
    )
    chromatic = displayed_spread > NEUTRAL_CHROMATICITY_SPREAD
    if chromatic.sum() == 0:
        return 0.0

    skin_dominant = np.argmax(skin_rgb, axis=1)
    displayed_dominant = np.argmax(displayed_colors, axis=1)
    return float(np.mean(skin_dominant[chromatic] == displayed_dominant[chromatic]))


def _fuse_score(signals: Dict[str, float]) -> float:
    """
    Weight the three signals into a single 0..1 liveness score.
    """
    swing_score = min(max(signals["chroma_swing"] / SWING_REFERENCE, 0.0), 1.0)
    agreement_score = min(max(signals["chroma_agreement"], 0.0), 1.0)
    dominant_score = min(max(signals["dominant_agreement"], 0.0), 1.0)
    return float(
        SCORE_WEIGHTS["chroma_agreement"] * agreement_score
        + SCORE_WEIGHTS["chroma_swing"] * swing_score
        + SCORE_WEIGHTS["dominant_agreement"] * dominant_score
    )


def _chromaticity(rgb: NDArray[Any]) -> NDArray[Any]:
    """
    Normalize a color to the simplex, so that only the color's direction matters and its
    brightness does not.
    """
    total = float(np.sum(rgb))
    if total <= 0:
        return np.full(3, 1 / 3)
    return np.asarray(rgb, dtype=np.float64) / total


def _to_chromaticity(colors: NDArray[Any]) -> NDArray[Any]:
    """
    Normalize a stack of colors to the simplex, row by row.
    """
    totals = colors.sum(axis=1, keepdims=True)
    safe_totals = np.where(totals > 0, totals, 1.0)
    normalized = colors / safe_totals
    return np.where(totals > 0, normalized, np.full_like(normalized, 1 / 3))


def _color_name(rgb: Tuple[int, int, int]) -> str:
    for name, palette_color in COLOR_PALETTE.items():
        if palette_color == rgb:
            return name
    if NEUTRAL_COLOR[1] == rgb:
        return NEUTRAL_COLOR[0]
    return "custom"
