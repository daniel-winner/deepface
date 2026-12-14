# built-in dependencies
import math
from dataclasses import dataclass
from threading import Lock
from typing import Any, List, Optional, Sequence, Tuple

# 3rd party dependencies
import numpy as np
from numpy.typing import NDArray

# project dependencies
from deepface.modules import modeling
from deepface.models.pose.MediaPipeFaceLandmarker import (
    EYE_A_BOTTOM,
    EYE_A_INNER,
    EYE_A_OUTER,
    EYE_A_TOP,
    EYE_B_BOTTOM,
    EYE_B_INNER,
    EYE_B_OUTER,
    EYE_B_TOP,
    LOWER_LIP,
    MOUTH_A_CORNER,
    MOUTH_B_CORNER,
    UPPER_LIP,
    FaceLandmarks,
)

# A shut eye and a shut mouth both sit at a nonzero ratio, so openness from geometry is
# measured as how far the ratio has moved past its own closed state, not as the ratio.
EYE_RATIO_CLOSED, EYE_RATIO_OPEN = 0.12, 0.30
JAW_RATIO_CLOSED, JAW_RATIO_OPEN = 0.25, 0.65


@dataclass
class FacePose:
    """
    One frame reduced to the numbers a motion liveness check reasons about.

    The angles are the decomposition of the landmarker's pose matrix and are expressed in the
    uploaded frame's image coordinates, in degrees. Which physical direction each sign means
    depends on how the client mirrored its own camera, so the client maps signs onto the
    directions it asks for and the verifier only checks that the sweep went far enough and
    came back.

    Args:
        yaw (float): head rotation about the image vertical axis.
        pitch (float): head rotation about the image horizontal axis.
        roll (float): head tilt about the viewing axis, used only to bound a real turn.
        jaw_open (float): 0 when the mouth is shut, 1 when it is wide open.
        eye_open (float): mean of both eyes, 1 when fully open and 0 when shut.
        eye_a_open (float): openness of the eye on the image left. Tracked per eye because a
            blink is one event and a subject who winks must not read as having blinked.
        eye_b_open (float): openness of the eye on the image right.
    """

    yaw: float
    pitch: float
    roll: float
    jaw_open: float
    eye_open: float
    eye_a_open: float
    eye_b_open: float


# the landmarker is expensive to build, so one is shared by the whole process
_pose_model: Any = None
_pose_model_lock = Lock()


def get_pose_model() -> Any:
    """
    Return the shared face landmarker, building it on first use
    Returns:
        model (Any): mediapipe face landmarker client
    """
    global _pose_model
    with _pose_model_lock:
        if _pose_model is None:
            _pose_model = modeling.build_model(task="face_pose", model_name="MediaPipe")
    return _pose_model


def extract_pose(img: NDArray[Any], model: Any = None) -> Optional[FacePose]:
    """
    Measure head pose plus mouth and eye openness in a frame.

    Args:
        img (np.ndarray): bgr frame
        model (Any): prebuilt landmarker client, defaults to the shared one

    Returns:
        pose (FacePose or None): None when no face is found or the landmarker reported no
            transformation matrix
    """
    landmarks = (model or get_pose_model()).analyze(img=img)
    if landmarks is None:
        return None

    angles = head_pose(landmarks)
    if angles is None:
        return None
    yaw, pitch, roll = angles

    pixels = _pixel_points(landmarks, img.shape)
    blendshapes = landmarks.blendshapes

    jaw = _openness(
        openness=blendshapes.get("jawOpen"),
        ratio=_ratio(
            _distance(pixels, UPPER_LIP, LOWER_LIP, axis=1),
            _distance(pixels, MOUTH_A_CORNER, MOUTH_B_CORNER, axis=0),
        ),
        closed=JAW_RATIO_CLOSED,
        opened=JAW_RATIO_OPEN,
    )
    eye_a_indices = (EYE_A_TOP, EYE_A_BOTTOM, EYE_A_OUTER, EYE_A_INNER)
    eye_b_indices = (EYE_B_TOP, EYE_B_BOTTOM, EYE_B_OUTER, EYE_B_INNER)
    eye_a = _eye_openness(pixels, blendshapes, eye_a_indices, "eyeBlinkLeft")
    eye_b = _eye_openness(pixels, blendshapes, eye_b_indices, "eyeBlinkRight")

    return FacePose(
        yaw=yaw,
        pitch=pitch,
        roll=roll,
        jaw_open=jaw,
        eye_open=(eye_a + eye_b) / 2,
        eye_a_open=eye_a,
        eye_b_open=eye_b,
    )


def head_pose(landmarks: FaceLandmarks) -> Optional[Tuple[float, float, float]]:
    """
    Split the landmarker's pose matrix into yaw, pitch and roll in degrees.

    The angles live in the uploaded frame's image coordinates, so a mirrored preview or a
    mirrored upload flips their sign. A client is responsible for telling the performer which
    physical direction each sign means; the verifier only checks the signed sweep, which is
    why the convention can stay in frame space instead of in the subject's own left and right.

    Args:
        landmarks (FaceLandmarks): landmarks of one frame

    Returns:
        angles (tuple or None): (yaw, pitch, roll) in degrees, None when no matrix came back
    """
    if landmarks.transformation_matrix is None:
        return None
    return _euler_from_rotation(landmarks.transformation_matrix[:3, :3])


def smooth(series: Sequence[float], window: int = 3) -> List[float]:
    """
    Median filter a series, so that one jittery frame cannot fake a motion peak.

    Args:
        series (Sequence[float]): values in temporal order
        window (int): filter width, anything below 3 leaves the series untouched

    Returns:
        smoothed (List[float]): same length as the input
    """
    if window < 3 or len(series) < window:
        return [float(value) for value in series]

    half = window // 2
    return [
        float(np.median(series[max(0, i - half) : min(len(series), i + half + 1)]))
        for i in range(len(series))
    ]


def _pixel_points(landmarks: FaceLandmarks, frame_shape: Tuple[int, ...]) -> NDArray[np.float64]:
    """Landmarks in pixels. Landmarks are normalized, and a ratio of normalized x to
    normalized y would be skewed by the frame's aspect ratio."""
    height, width = int(frame_shape[0]), int(frame_shape[1])
    points = np.asarray(landmarks.points[:, :2], dtype=np.float64)
    return points * np.array([width, height], dtype=np.float64)


def _euler_from_rotation(rotation: NDArray[Any]) -> Tuple[float, float, float]:
    """
    Split a rotation matrix into (yaw, pitch, roll), in degrees.

    For R = Ry(yaw) @ Rx(pitch) @ Rz(roll) the entries R[1][2], R[0][2], R[2][2], R[1][0]
    and R[1][1] each carry a single angle, so the split is exact apart from the gimbal lock
    near pitch 90 degrees, which no head motion reaches.

    The signs of yaw and pitch are against the textbook y-down decomposition, and that is
    measured, not guessed: on a live webcam a performer who turned or nodded the way the
    prompts asked failed every signed action while the opposite direction passed, on both
    the browser's live readout and the server's verdict. Mediapipe's fitted matrix turns in
    the opposite sense on these two axes, so the negations below are what make a positive
    yaw the subject's own right and a positive pitch the chin up, which is the convention
    the challenge signs, the demo prompts and the docs are written against.
    """
    pitch = math.asin(max(-1.0, min(1.0, float(rotation[1, 2]))))
    if abs(math.cos(pitch)) < 1e-6:
        return 0.0, math.degrees(pitch), math.degrees(
            math.atan2(-float(rotation[0, 1]), float(rotation[0, 0]))
        )
    yaw = math.atan2(-float(rotation[0, 2]), float(rotation[2, 2]))
    roll = math.atan2(float(rotation[1, 0]), float(rotation[1, 1]))
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


def _eye_openness(
    pixels: NDArray[np.float64],
    blendshapes: Any,
    indices: Tuple[int, int, int, int],
    blink_key: str,
) -> float:
    """Openness of one eye, from its blink blendshape or from its ratio when absent."""
    top, bottom, outer, inner = indices
    blink = blendshapes.get(blink_key)
    return _openness(
        openness=None if blink is None else 1.0 - float(blink),
        ratio=_ratio(
            _distance(pixels, top, bottom, axis=1), _distance(pixels, outer, inner, axis=0)
        ),
        closed=EYE_RATIO_CLOSED,
        opened=EYE_RATIO_OPEN,
    )


def _openness(openness: Optional[float], ratio: float, closed: float, opened: float) -> float:
    """
    Blendshape score when the landmarker reports one, otherwise a normalized ratio.

    The ratio path exists because the blendshapes are only there when they were asked for,
    and because a ratio degrades gracefully where a missing score would not.
    """
    if openness is not None:
        return float(min(max(openness, 0.0), 1.0))
    if opened <= closed:
        return 0.0
    return float(min(max((ratio - closed) / (opened - closed), 0.0), 1.0))


def _distance(points: NDArray[np.float64], first: int, second: int, axis: int) -> float:
    return float(abs(points[first, axis] - points[second, axis]))


def _ratio(numerator: float, denominator: float) -> float:
    if denominator <= 1e-6:
        return 0.0
    return numerator / denominator
