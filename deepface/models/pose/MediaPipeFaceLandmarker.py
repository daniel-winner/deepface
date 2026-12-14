# built-in dependencies
from dataclasses import dataclass
from threading import Lock
from typing import Any, Dict, Optional

# 3rd party dependencies
import cv2
import numpy as np
from numpy.typing import NDArray

# project dependencies
from deepface.commons import weight_utils
from deepface.commons.logger import Logger

logger = Logger()

# the landmarker is not redistributable through pip, so its weights are fetched on first use
# like every other deepface model
FACE_LANDMARKER_FILE = "face_landmarker.task"
FACE_LANDMARKER_URLS = [
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task",
]

# mediapipe numbers the face mesh by image side, not by the subject's own left and right,
# so the groups are named after the side of the image they land on for a subject facing
# the camera: group a on the image left, group b on the image right
EYE_A_OUTER, EYE_A_INNER, EYE_A_TOP, EYE_A_BOTTOM = 33, 133, 159, 145
EYE_B_OUTER, EYE_B_INNER, EYE_B_TOP, EYE_B_BOTTOM = 263, 362, 386, 374
MOUTH_A_CORNER, MOUTH_B_CORNER = 61, 291
UPPER_LIP, LOWER_LIP = 13, 14


@dataclass
class FaceLandmarks:
    """
    What the landmarker reports for one frame.

    Args:
        points (np.ndarray): (478, 3) landmark positions in normalized image coordinates,
            where x and y span 0..1 and z is depth relative to the face center.
        blendshapes (Dict[str, float]): 52 expression scores in 0..1, e.g. jawOpen.
        transformation_matrix (np.ndarray): (4, 4) pose matrix from the landmarker's fitted
            face model into the camera frame, None when it was not requested.
    """

    points: NDArray[Any]
    blendshapes: Dict[str, float]
    transformation_matrix: Optional[NDArray[np.float64]] = None


class FaceLandmarkerClient:
    """
    MediaPipe Tasks FaceLandmarker wrapper. It needs mediapipe 1.x, whose Tasks API
    replaced the Solutions API that deepface's mediapipe face detector is built on.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self.landmarker = self.build_model()

    def build_model(self) -> Any:
        """
        Build the mediapipe face landmarker, downloading its weights on first use
        Returns:
            landmarker (Any): mediapipe vision.FaceLandmarker
        """
        try:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
        except ModuleNotFoundError as err:
            raise ImportError(
                "Face pose estimation is an optional capability, ensure the library is "
                "installed. Please install using: pip install 'mediapipe>=1.0'"
            ) from err

        if not hasattr(vision, "FaceLandmarker"):
            raise ImportError(
                "Face pose estimation needs the MediaPipe Tasks API, which mediapipe 0.10.x "
                "does not ship. Please install using: pip install 'mediapipe>=1.0'"
            )

        model_path = weight_utils.download_weights_if_necessary(
            file_name=FACE_LANDMARKER_FILE, source_url=FACE_LANDMARKER_URLS
        )
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            min_face_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        return vision.FaceLandmarker.create_from_options(options)

    def analyze(self, img: NDArray[Any]) -> Optional[FaceLandmarks]:
        """
        Locate the largest face in a frame and report its landmarks and expression scores.

        Args:
            img (np.ndarray): bgr frame

        Returns:
            landmarks (FaceLandmarks or None): None when the frame holds no face
        """
        if img is None or img.ndim != 3 or img.shape[2] != 3:
            return None

        import mediapipe as mp

        rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        with self._lock:
            result = self.landmarker.detect(frame)

        if not result.face_landmarks:
            return None

        mesh = result.face_landmarks[0]
        points = np.array([[point.x, point.y, point.z] for point in mesh], dtype=np.float64)

        blendshapes: Dict[str, float] = {}
        if result.face_blendshapes:
            blendshapes = {
                item.category_name: float(item.score) for item in result.face_blendshapes[0]
            }

        matrix = None
        if result.facial_transformation_matrixes:
            flat = np.asarray(result.facial_transformation_matrixes[0], dtype=np.float64)
            matrix = flat.reshape(4, 4)

        return FaceLandmarks(points=points, blendshapes=blendshapes, transformation_matrix=matrix)
