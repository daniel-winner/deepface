# built-in dependencies
import traceback
from typing import Optional, Union, Dict, Any, Tuple, List

# 3rd party dependencies
import numpy as np
from numpy.typing import NDArray

# project dependencies
from deepface import DeepFace
from deepface.commons import challenge_utils, image_utils
from deepface.commons.logger import Logger
from deepface.modules import liveness, motion

logger = Logger()


# pylint: disable=broad-except, too-many-positional-arguments


def to_native(obj: Any) -> Any:
    """
    Recursively converts numpy types in a response into core python types
    so that the response is json serializable regardless of the flask version.
    """
    if isinstance(obj, dict):
        return {to_native(key): to_native(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [to_native(item) for item in obj]
    if isinstance(obj, tuple):
        return tuple(to_native(item) for item in obj)
    if isinstance(obj, np.ndarray):
        return to_native(obj.tolist())
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def represent(
    img_path: Union[str, NDArray[Any]],
    model_name: str,
    detector_backend: str,
    enforce_detection: bool,
    align: bool,
    anti_spoofing: bool,
    max_faces: Optional[int] = None,
) -> Tuple[Dict[str, Any], int]:
    try:
        result = {}
        embedding_objs = DeepFace.represent(
            img_path=img_path,
            model_name=model_name,
            detector_backend=detector_backend,
            enforce_detection=enforce_detection,
            align=align,
            anti_spoofing=anti_spoofing,
            max_faces=max_faces,
        )
        result["results"] = embedding_objs
        return to_native(result), 200
    except Exception as err:
        tb_str = traceback.format_exc()
        logger.error(str(err))
        logger.error(tb_str)
        return {"error": f"Exception while representing: {str(err)} - {tb_str}"}, 400


def verify(
    img1_path: Union[str, NDArray[Any]],
    img2_path: Union[str, NDArray[Any]],
    model_name: str,
    detector_backend: str,
    distance_metric: str,
    enforce_detection: bool,
    align: bool,
    anti_spoofing: bool,
) -> Tuple[Dict[str, Any], int]:
    try:
        obj = DeepFace.verify(
            img1_path=img1_path,
            img2_path=img2_path,
            model_name=model_name,
            detector_backend=detector_backend,
            distance_metric=distance_metric,
            align=align,
            enforce_detection=enforce_detection,
            anti_spoofing=anti_spoofing,
        )
        return to_native(obj), 200
    except Exception as err:
        tb_str = traceback.format_exc()
        logger.error(str(err))
        logger.error(tb_str)
        return {"error": f"Exception while verifying: {str(err)} - {tb_str}"}, 400


def analyze(
    img_path: Union[str, NDArray[Any]],
    actions: List[str],
    detector_backend: str,
    enforce_detection: bool,
    align: bool,
    anti_spoofing: bool,
) -> Tuple[Dict[str, Any], int]:
    try:
        result = {}
        demographies = DeepFace.analyze(
            img_path=img_path,
            actions=actions,
            detector_backend=detector_backend,
            enforce_detection=enforce_detection,
            align=align,
            silent=True,
            anti_spoofing=anti_spoofing,
        )
        result["results"] = demographies
        return to_native(result), 200
    except Exception as err:
        tb_str = traceback.format_exc()
        logger.error(str(err))
        logger.error(tb_str)
        return {"error": f"Exception while analyzing: {str(err)} - {tb_str}"}, 400


def register(
    img: Union[str, NDArray[Any]],
    model_name: str,
    detector_backend: str,
    enforce_detection: bool,
    align: bool,
    l2_normalize: bool,
    expand_percentage: int,
    normalization: str,
    anti_spoofing: bool,
    img_name: Optional[str],
    database_type: str,
    connection_details: str,
) -> Tuple[Dict[str, Any], int]:
    try:
        obj = DeepFace.register(
            img=img,
            img_name=img_name,
            model_name=model_name,
            detector_backend=detector_backend,
            enforce_detection=enforce_detection,
            align=align,
            l2_normalize=l2_normalize,
            expand_percentage=expand_percentage,
            normalization=normalization,
            anti_spoofing=anti_spoofing,
            database_type=database_type,
            connection_details=connection_details,
        )
        return to_native(obj), 200
    except Exception as err:
        tb_str = traceback.format_exc()
        logger.error(str(err))
        logger.error(tb_str)
        return {"error": f"Exception while registering: {str(err)} - {tb_str}"}, 400


def search(
    img: Union[str, NDArray[Any]],
    model_name: str,
    detector_backend: str,
    distance_metric: str,
    enforce_detection: bool,
    align: bool,
    l2_normalize: bool,
    expand_percentage: int,
    normalization: str,
    anti_spoofing: bool,
    similarity_search: bool,
    k: Optional[int],
    database_type: str,
    connection_details: str,
    search_method: str,
) -> Tuple[Dict[str, Any], int]:
    try:
        result = {}
        results = DeepFace.search(
            img=img,
            model_name=model_name,
            detector_backend=detector_backend,
            distance_metric=distance_metric,
            enforce_detection=enforce_detection,
            align=align,
            l2_normalize=l2_normalize,
            expand_percentage=expand_percentage,
            normalization=normalization,
            anti_spoofing=anti_spoofing,
            similarity_search=similarity_search,
            k=k,
            database_type=database_type,
            connection_details=connection_details,
            search_method=search_method,
            return_type="dict",
        )

        result["results"] = results
        return to_native(result), 200

    except Exception as err:
        tb_str = traceback.format_exc()
        logger.error(str(err))
        logger.error(tb_str)
        return {"error": f"Exception while searching: {str(err)} - {tb_str}"}, 400


def build_index(
    model_name: str,
    detector_backend: str,
    align: bool,
    l2_normalize: bool,
    database_type: str,
    connection_details: str,
) -> Tuple[Dict[str, Any], int]:
    try:
        DeepFace.build_index(
            model_name=model_name,
            detector_backend=detector_backend,
            align=align,
            l2_normalize=l2_normalize,
            database_type=database_type,
            connection_details=connection_details,
        )
        return {"message": "Index built successfully"}, 200
    except Exception as err:
        tb_str = traceback.format_exc()
        logger.error(str(err))
        logger.error(tb_str)
        return {"error": f"Exception while building index: {str(err)} - {tb_str}"}, 400


def liveness_challenge(
    secret: str,
    ttl_seconds: int,
    kind: str,
    num_phases: int,
    frames_per_phase: Optional[int],
    difficulty: str,
) -> Tuple[Dict[str, Any], int]:
    """
    Issue a liveness challenge of whichever kind the caller asked for.

    'frames_per_phase' names the number of frames to capture per color phase for a flash
    challenge and per action for a motion one; it is the same knob under two names because
    the two challenges count different things.
    """
    try:
        if kind == motion.CHALLENGE_KIND:
            challenge = motion.issue_challenge(
                secret=secret,
                difficulty=difficulty,
                ttl_seconds=ttl_seconds,
                frames_per_action=frames_per_phase,
            )
        elif kind == liveness.CHALLENGE_KIND:
            challenge = liveness.issue_challenge(
                secret=secret,
                num_phases=num_phases,
                ttl_seconds=ttl_seconds,
                frames_per_phase=frames_per_phase or liveness.DEFAULT_FRAMES_PER_PHASE,
            )
        else:
            raise ValueError(f"Unknown liveness kind '{kind}'. Use 'flash' or 'motion'.")
        return to_native(challenge), 200
    except Exception as err:
        tb_str = traceback.format_exc()
        logger.error(str(err))
        logger.error(tb_str)
        return {"error": f"Exception while issuing liveness challenge: {err} - {tb_str}"}, 400


# pylint: disable=too-many-positional-arguments
def liveness_verify(
    secret: str,
    token: str,
    frames: List[Dict[str, Any]],
    detector_backend: str,
    min_frames_per_phase: int,
    anti_spoofing: bool,
) -> Tuple[Dict[str, Any], int]:
    """
    Verify uploaded frames against the challenge their signed token commits to.

    The token says which analyzer to use, so one endpoint serves both kinds and a frame set
    can only ever be judged against the challenge that was issued for it.
    """
    try:
        kind = challenge_utils.read_challenge_kind(secret, token)
        if kind == motion.CHALLENGE_KIND:
            result = _verify_motion(
                secret=secret,
                token=token,
                frames=frames,
                detector_backend=detector_backend,
                anti_spoofing=anti_spoofing,
            )
        elif kind == liveness.CHALLENGE_KIND:
            result = _verify_flash(
                secret=secret,
                token=token,
                frames=frames,
                detector_backend=detector_backend,
                min_frames_per_phase=min_frames_per_phase,
                anti_spoofing=anti_spoofing,
            )
        else:
            raise ValueError(f"Unknown liveness challenge kind '{kind}'.")
        return result, 200
    except Exception as err:
        tb_str = traceback.format_exc()
        logger.error(str(err))
        logger.error(tb_str)
        return {"error": f"Exception while verifying liveness: {str(err)} - {tb_str}"}, 400


def liveness_progress(
    secret: str,
    token: str,
    action_index: int,
    frames: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], int]:
    """
    Judge one action of a motion challenge as soon as its frames have been captured.

    A client calls this between actions so the performer can see, while there is still time to
    correct it, whether the motion they just made counted. Only motion challenges have a per
    action unit to report on: a flash challenge is judged as one chromatic sequence across all of
    its phases, and a prefix of that sequence says nothing on its own.

    The report is advisory. The final verify measures the same frames again and decides on its
    own, so this endpoint cannot be used to talk a face into a pass.
    """
    try:
        kind = challenge_utils.read_challenge_kind(secret, token)
        if kind != motion.CHALLENGE_KIND:
            raise ValueError(
                f"Progress can only be reported for a '{motion.CHALLENGE_KIND}' challenge, "
                f"but this token was issued for '{kind}'."
            )

        actions, difficulty = motion.read_challenge_settings(secret=secret, token=token)
        grouped_images = _group_frames(frames=frames, num_slots=len(actions), slot_key="action")
        if not grouped_images[action_index]:
            raise ValueError(f"No frames were given for action {action_index} of this challenge.")

        action_frames = [
            image_utils.load_image_from_base64(encoded_img)
            for encoded_img in grouped_images[action_index]
        ]
        result = motion.analyze_action(
            actions=actions,
            action_index=action_index,
            action_frames=action_frames,
            difficulty=difficulty,
        )
        return to_native(result), 200
    except Exception as err:
        tb_str = traceback.format_exc()
        logger.error(str(err))
        logger.error(tb_str)
        return {"error": f"Exception while verifying liveness progress: {str(err)} - {tb_str}"}, 400


# how many frames one anti spoofing run may carry. FasNet only scores a handful of them, but
# every uploaded frame is decoded before that, so the upload itself is bounded here.
ANTISPOOF_MAX_FRAMES = 30


def liveness_antispoofing(
    frames: List[Any],
    detector_backend: str = "opencv",
    max_frames: int = liveness.DEFAULT_ANTISPOOF_FRAMES,
) -> Tuple[Dict[str, Any], int]:
    """
    Run the passive fasnet verdict over a set of uploaded frames and nothing else.

    This is the FasNet signal on its own, for testing it against a live face, a photo, a screen
    replay or a recording without a challenge in the way: no token, no motion, no screen colors.
    The challenge verifiers report the same verdict beside theirs as an independent signal.

    Args:
        frames (List[Any]): base64 data urls, in capture order.
        detector_backend (str): face detector used to locate the face in a frame.
        max_frames (int): how many of the frames fasnet scores, spread across the upload.

    Returns:
        result (Tuple[Dict, int]): the fasnet verdict, or an error and a 400.
    """
    try:
        if not isinstance(frames, list) or len(frames) == 0:
            raise ValueError("No frames were given for the anti spoofing check.")
        if len(frames) > ANTISPOOF_MAX_FRAMES:
            raise ValueError(f"At most {ANTISPOOF_MAX_FRAMES} frames may be uploaded at once.")

        # one frame per group: the sampler spreads its samples across groups and takes the first
        # frame of each that carries a face, so a burst of frames becomes that many chances to
        # find a face rather than one
        uploaded = [
            [image_utils.load_image_from_base64(encoded_img)] for encoded_img in frames
        ]
        result = liveness.analyze_antispoofing(
            phase_frames=uploaded,
            detector_backend=detector_backend,
            max_frames=max(1, int(max_frames)),
        )
        return to_native(result), 200
    except Exception as err:
        tb_str = traceback.format_exc()
        logger.error(str(err))
        logger.error(tb_str)
        return {"error": f"Exception while running anti spoofing: {str(err)} - {tb_str}"}, 400


def _verify_flash(
    secret: str,
    token: str,
    frames: List[Dict[str, Any]],
    detector_backend: str,
    min_frames_per_phase: int,
    anti_spoofing: bool,
) -> Dict[str, Any]:
    """Judge whether the skin of a face tracked the color sequence that was displayed."""
    colors = liveness.read_challenge(secret=secret, token=token)
    grouped_images = _group_frames(frames=frames, num_slots=len(colors), slot_key="phase")
    phase_frames = [
        [image_utils.load_image_from_base64(encoded_img) for encoded_img in group]
        for group in grouped_images
    ]
    result = liveness.analyze_flash_liveness(
        phase_frames=phase_frames,
        colors=[color for _, color in colors],
        detector_backend=detector_backend,
        min_frames_per_phase=min_frames_per_phase,
    )
    if anti_spoofing:
        result["antispoofing"] = _antispoofing(phase_frames, detector_backend)
    return result


def _verify_motion(
    secret: str,
    token: str,
    frames: List[Dict[str, Any]],
    detector_backend: str,
    anti_spoofing: bool,
) -> Dict[str, Any]:
    """Judge whether a face performed the motions its challenge asked for."""
    actions, difficulty = motion.read_challenge_settings(secret=secret, token=token)
    grouped_images = _group_frames(frames=frames, num_slots=len(actions), slot_key="action")
    action_frames = [
        [image_utils.load_image_from_base64(encoded_img) for encoded_img in group]
        for group in grouped_images
    ]
    result = motion.analyze_motion_liveness(
        action_frames=action_frames, actions=actions, difficulty=difficulty
    )
    if anti_spoofing:
        result["antispoofing"] = _antispoofing(action_frames, detector_backend)
    return result


def _antispoofing(frames: List[List[NDArray[Any]]], detector_backend: str) -> Dict[str, Any]:
    """
    Run the passive fasnet verdict over a few frames and report it beside the active one.

    It is never merged into the challenge verdict: fasnet judges whether a face looks natural
    under its own lighting, while a liveness challenge asks whether the face did something a
    photo cannot do. A face lit by saturated screen colors looks unnatural to fasnet even
    though it proves a live three dimensional face, so the caller weighs the two.
    """
    return liveness.analyze_antispoofing(
        phase_frames=frames, detector_backend=detector_backend
    )


def _group_frames(
    frames: List[Dict[str, Any]], num_slots: int, slot_key: str
) -> List[List[str]]:
    """
    Sort the uploaded frames into one bucket per slot, keeping upload order within a bucket so
    that slots may arrive out of order.

    A slot is a color phase for a flash challenge and an action for a motion one, which is why
    the key is a parameter rather than a fixed field name.
    """
    if not isinstance(frames, list) or len(frames) == 0:
        raise ValueError("Expected a non empty 'frames' list in the request.")

    grouped: List[List[str]] = [[] for _ in range(num_slots)]
    for frame in frames:
        if not isinstance(frame, dict):
            raise ValueError(
                f"Every item of 'frames' must be an object with '{slot_key}' and 'img'."
            )
        slot = frame.get(slot_key)
        encoded_img = frame.get("img")
        if not isinstance(slot, int) or not 0 <= slot < num_slots:
            raise ValueError(f"'{slot}' is not a valid {slot_key} index for this challenge.")
        if not encoded_img:
            raise ValueError(f"{slot_key} {slot} has a frame without an 'img'.")
        grouped[slot].append(encoded_img)
    return grouped
