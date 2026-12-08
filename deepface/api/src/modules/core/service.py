# built-in dependencies
import traceback
from typing import Optional, Union, Dict, Any, Tuple, List

# 3rd party dependencies
import numpy as np
from numpy.typing import NDArray

# project dependencies
from deepface import DeepFace
from deepface.commons import image_utils
from deepface.commons.logger import Logger
from deepface.modules import liveness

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
    num_phases: int,
    frames_per_phase: int,
) -> Tuple[Dict[str, Any], int]:
    try:
        challenge = liveness.issue_challenge(
            secret=secret,
            num_phases=num_phases,
            ttl_seconds=ttl_seconds,
            frames_per_phase=frames_per_phase,
        )
        return to_native(challenge), 200
    except Exception as err:
        tb_str = traceback.format_exc()
        logger.error(str(err))
        logger.error(tb_str)
        return {"error": f"Exception while issuing liveness challenge: {err} - {tb_str}"}, 400


def liveness_verify(
    secret: str,
    token: str,
    frames: List[Dict[str, Any]],
    detector_backend: str,
    min_frames_per_phase: int,
    anti_spoofing: bool,
) -> Tuple[Dict[str, Any], int]:
    try:
        colors = liveness.read_challenge(secret=secret, token=token)
        grouped_images = _group_frames_by_phase(frames=frames, num_phases=len(colors))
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
            # the passive fasnet verdict is reported beside the reflection one and never
            # merged into it, so a caller can weigh the two signals on its own
            result["antispoofing"] = liveness.analyze_antispoofing(
                phase_frames=phase_frames, detector_backend=detector_backend
            )
        return to_native(result), 200
    except Exception as err:
        tb_str = traceback.format_exc()
        logger.error(str(err))
        logger.error(tb_str)
        return {"error": f"Exception while verifying liveness: {str(err)} - {tb_str}"}, 400


def _group_frames_by_phase(frames: List[Dict[str, Any]], num_phases: int) -> List[List[str]]:
    """
    Sort the uploaded frames into one bucket per color phase, keeping upload order within
    a bucket so that phases may arrive out of order.
    """
    if not isinstance(frames, list) or len(frames) == 0:
        raise ValueError("Expected a non empty 'frames' list in the request.")

    grouped: List[List[str]] = [[] for _ in range(num_phases)]
    for frame in frames:
        if not isinstance(frame, dict):
            raise ValueError("Every item of 'frames' must be an object with 'phase' and 'img'.")
        phase = frame.get("phase")
        encoded_img = frame.get("img")
        if not isinstance(phase, int) or not 0 <= phase < num_phases:
            raise ValueError(f"'{phase}' is not a valid phase index for this challenge.")
        if not encoded_img:
            raise ValueError(f"Phase {phase} has a frame without an 'img'.")
        grouped[phase].append(encoded_img)
    return grouped
