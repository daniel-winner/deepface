# built-in dependencies
import base64
import random
import unittest
from typing import Any, Dict, List, Tuple
from unittest.mock import patch

# 3rd party dependencies
import cv2
import numpy as np
import pytest

# project dependencies
from deepface.models.Detector import DetectedFace, FacialAreaRegion
from deepface.modules import liveness

# A flat colored patch stands in for a face, so the skin color the analyzer measures is
# exactly what the test put there. Running the real detector would need a model download
# and would tie these tests to the network.
FACE_BOX = (80, 60, 160, 160)
FRAME_SHAPE = (240, 320)
BACKGROUND = 30
LEFT_EYE = (110, 100)
RIGHT_EYE = (190, 100)

# one neutral phase plus five hues, in the order a shuffled challenge returns them
COLOR_SEQUENCE: List[Tuple[str, Tuple[int, int, int]]] = [
    ("white", (235, 235, 235)),
    ("green", (35, 220, 35)),
    ("red", (220, 35, 35)),
    ("blue", (35, 35, 220)),
    ("yellow", (220, 220, 35)),
    ("magenta", (220, 35, 220)),
]
COLORS = [color for _, color in COLOR_SEQUENCE]

# rough reflectance of a face, used to turn a displayed color into the skin color it produces
SKIN_ALBEDO = np.array([0.72, 0.52, 0.40])


def lit_skin(
    color: Tuple[int, int, int], ambient: Tuple[int, int, int] = (60, 55, 50)
) -> Tuple[int, int, int]:
    """The skin color a real face shows when the screen paints it with `color`."""
    illumination = np.array(color, dtype=np.float64) / 255 * 170 + np.array(
        ambient, dtype=np.float64
    )
    return tuple(int(value) for value in np.clip(SKIN_ALBEDO * illumination, 0, 255))


def make_frame(skin_rgb: Tuple[int, int, int]) -> np.ndarray:
    frame = np.full((*FRAME_SHAPE, 3), BACKGROUND, dtype=np.uint8)
    x, y, w, h = FACE_BOX
    # frames are bgr, the color sequence is expressed in rgb
    frame[y : y + h, x : x + w] = (skin_rgb[2], skin_rgb[1], skin_rgb[0])
    return frame


def make_blank_frame() -> np.ndarray:
    return np.full((*FRAME_SHAPE, 3), BACKGROUND, dtype=np.uint8)


# pylint: disable=too-few-public-methods
class FakeFasnet:
    """Stands in for the FasNet weights so tests never download a model."""

    def __init__(self, verdicts):
        self.verdicts = verdicts
        self.calls = 0

    def analyze(self, **kwargs):
        del kwargs
        verdict = self.verdicts[min(self.calls, len(self.verdicts) - 1)]
        self.calls += 1
        return verdict


def detect_faces_with_synth_face(
    detector_backend: str,
    img: Any,
    align: bool = True,
    expand_percentage: int = 0,
    max_faces: Any = None,
) -> List[DetectedFace]:
    """
    Stand in for a real detector. A frame with no face is the uniform blank one, so tests
    can drop a phase by feeding blank frames instead of ordering detector calls.
    """
    del detector_backend, align, expand_percentage, max_faces
    if float(img.std()) == 0.0:
        return []

    x, y, w, h = FACE_BOX
    region = FacialAreaRegion(
        x=x, y=y, w=w, h=h, left_eye=LEFT_EYE, right_eye=RIGHT_EYE, confidence=0.9
    )
    return [DetectedFace(img=img[y : y + h, x : x + w], facial_area=region, confidence=0.9)]


# pylint: disable=too-many-public-methods
class TestChallenge(unittest.TestCase):
    def test_issue_and_read_round_trip(self):
        challenge = liveness.issue_challenge(secret="s3cret", num_phases=6, ttl_seconds=60)
        expected = [(item["name"], tuple(item["rgb"])) for item in challenge["colors"]]
        self.assertEqual(
            liveness.read_challenge(secret="s3cret", token=challenge["challenge"]), expected
        )
        self.assertEqual(challenge["frames_per_phase"], liveness.DEFAULT_FRAMES_PER_PHASE)

    def test_sequence_holds_one_neutral_and_distinct_hues(self):
        sequence = liveness.build_color_sequence(num_phases=6, rng=random.Random(7))
        names = [name for name, _ in sequence]
        self.assertEqual(len(names), 6)
        self.assertEqual(len(set(names)), 6)
        self.assertIn(liveness.NEUTRAL_COLOR[0], names)

    def test_too_few_phases_is_rejected(self):
        with self.assertRaises(ValueError):
            liveness.issue_challenge(secret="s3cret", num_phases=2)

    def test_tampered_signature_is_rejected(self):
        challenge = liveness.issue_challenge(secret="s3cret")
        body, _, _ = challenge["challenge"].rpartition(".")
        with self.assertRaises(ValueError):
            liveness.read_challenge(secret="s3cret", token=f"{body}.{'0' * 64}")

    def test_tampered_payload_is_rejected(self):
        challenge = liveness.issue_challenge(secret="s3cret")
        _, _, signature = challenge["challenge"].rpartition(".")
        forged = base64.urlsafe_b64encode(b'{"c":[[1,2,3]],"iat":0,"exp":9999999999}')
        with self.assertRaises(ValueError):
            liveness.read_challenge(
                secret="s3cret", token=f"{forged.decode().rstrip('=')}.{signature}"
            )

    def test_wrong_secret_is_rejected(self):
        challenge = liveness.issue_challenge(secret="s3cret")
        with self.assertRaises(ValueError):
            liveness.read_challenge(secret="another-secret", token=challenge["challenge"])

    def test_expired_challenge_is_rejected(self):
        challenge = liveness.issue_challenge(secret="s3cret", ttl_seconds=-1)
        with self.assertRaises(ValueError):
            liveness.read_challenge(secret="s3cret", token=challenge["challenge"])

    def test_malformed_tokens_are_rejected(self):
        for token in ["", "no-dot-here", "a.b"]:
            with self.assertRaises(ValueError):
                liveness.read_challenge(secret="s3cret", token=token)


class TestAnalyzeFlashLiveness(unittest.TestCase):
    def phases(self, skin_fn, frames_per_phase: int = 3) -> List[List[np.ndarray]]:
        return [[make_frame(skin_fn(color)) for _ in range(frames_per_phase)] for color in COLORS]

    def analyze(self, groups, **kwargs) -> Dict[str, Any]:
        with patch.object(liveness.detection, "detect_faces", detect_faces_with_synth_face):
            return liveness.analyze_flash_liveness(phase_frames=groups, colors=COLORS, **kwargs)

    def test_face_lit_by_the_screen_is_live(self):
        result = self.analyze(self.phases(lit_skin))
        self.assertTrue(result["is_real"])
        self.assertIsNone(result["reject_reason"])
        self.assertEqual(result["phases_used"], len(COLORS))
        self.assertGreater(result["score"], 0.8)
        self.assertGreater(result["signals"]["chroma_agreement"], 0.9)
        self.assertEqual(result["signals"]["dominant_agreement"], 1.0)

    def test_static_photo_is_rejected(self):
        """A photo shows the same color whatever the page displays, so nothing swings."""
        result = self.analyze(self.phases(lambda color: (168, 132, 116)))
        self.assertFalse(result["is_real"])
        self.assertEqual(result["reject_reason"], "no_chromatic_response")
        self.assertLess(result["signals"]["chroma_swing"], 0.05)

    def test_screen_replay_is_rejected(self):
        """A phone replaying a video is self lit and ignores the ambient screen colors."""
        result = self.analyze(self.phases(lambda color: (238, 228, 222)))
        self.assertFalse(result["is_real"])
        self.assertEqual(result["reject_reason"], "no_chromatic_response")

    def test_complementary_response_is_rejected(self):
        """Swinging is not enough: the swing has to follow the displayed direction."""
        result = self.analyze(self.phases(lambda color: lit_skin((color[2], color[1], color[0]))))
        self.assertFalse(result["is_real"])
        self.assertGreater(result["signals"]["chroma_swing"], 0.3)
        self.assertEqual(result["reject_reason"], "skin_does_not_track_screen")

    def test_phases_without_a_face_are_dropped(self):
        groups = self.phases(lit_skin)
        groups[1] = [make_blank_frame() for _ in range(3)]
        result = self.analyze(groups)
        self.assertEqual(result["phases_used"], len(COLORS) - 1)
        self.assertEqual(result["phases"][1]["frames_used"], 0)
        self.assertIsNone(result["phases"][1]["skin_rgb"])
        self.assertTrue(result["is_real"])

    def test_too_many_dropped_phases_is_reported_as_such(self):
        groups = self.phases(lit_skin)
        for index in (0, 1, 2, 3):
            groups[index] = [make_blank_frame() for _ in range(3)]
        result = self.analyze(groups)
        self.assertFalse(result["is_real"])
        self.assertEqual(result["reject_reason"], "not_enough_phases")
        self.assertEqual(result["phases_used"], 2)

    def test_phase_below_min_frames_per_phase_is_dropped(self):
        groups = self.phases(lit_skin)
        groups[2] = groups[2][:1]
        result = self.analyze(groups, min_frames_per_phase=2)
        self.assertEqual(result["phases"][2]["frames_used"], 1)
        self.assertIsNone(result["phases"][2]["skin_rgb"])
        self.assertEqual(result["phases_used"], len(COLORS) - 1)

    def test_face_smaller_than_min_face_size_is_dropped(self):
        result = self.analyze(self.phases(lit_skin), min_face_size=400)
        self.assertFalse(result["is_real"])
        self.assertEqual(result["reject_reason"], "not_enough_phases")
        self.assertEqual(result["phases_used"], 0)

    def test_mismatched_group_count_is_rejected(self):
        with self.assertRaises(ValueError):
            liveness.analyze_flash_liveness(phase_frames=[[], []], colors=COLORS)

    def test_single_color_phase_is_rejected(self):
        with self.assertRaises(ValueError):
            liveness.analyze_flash_liveness(
                phase_frames=[[make_frame((1, 2, 3))]], colors=[(1, 2, 3)]
            )


class TestAnalyzeAntispoofing(unittest.TestCase):
    def groups(self) -> List[List[np.ndarray]]:
        return [[make_frame(lit_skin(color))] for color in COLORS]

    def analyze(self, groups, verdicts, **kwargs) -> Dict[str, Any]:
        fake = FakeFasnet(verdicts)
        with patch.object(
            liveness.detection, "detect_faces", detect_faces_with_synth_face
        ), patch.object(liveness.modeling, "build_model", return_value=fake):
            return liveness.analyze_antispoofing(phase_frames=groups, **kwargs)

    def test_majority_of_frames_decides_the_verdict(self):
        result = self.analyze(self.groups(), [(True, 0.9), (True, 0.8), (False, 0.7)])
        self.assertTrue(result["is_real"])
        self.assertEqual(result["frames_analyzed"], 3)
        self.assertEqual(result["frames_real"], 2)
        self.assertEqual(result["antispoof_score"], 0.8)

    def test_majority_of_fake_frames_is_rejected(self):
        result = self.analyze(self.groups(), [(False, 0.9), (False, 0.8), (True, 0.7)])
        self.assertFalse(result["is_real"])

    def test_phases_without_a_face_yield_no_verdict(self):
        groups = self.groups()
        for index in (0, 2, 5):
            groups[index] = [make_blank_frame()]
        result = self.analyze(groups, [(True, 0.9)])
        self.assertEqual(result["frames_analyzed"], 0)
        self.assertEqual(result["frames_real"], 0)
        self.assertFalse(result["is_real"])


# the api is an optional extra, skip these tests when it is not installed
pytest.importorskip("flask", reason="the api extra is not installed")
pytest.importorskip("flask_cors", reason="the api extra is not installed")

# project dependencies
# pylint: disable=wrong-import-position
from deepface.api.src.app import create_app


class TestLivenessApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        app = create_app()
        app.config["TESTING"] = True
        cls.client = app.test_client()

    @staticmethod
    def to_data_url(frame: np.ndarray) -> str:
        ok, buffer = cv2.imencode(".jpg", frame)
        if not ok:
            raise RuntimeError("could not encode the synthetic frame")
        return "data:image/jpeg;base64," + base64.b64encode(buffer.tobytes()).decode("utf-8")

    def test_demo_page_is_served_and_reachable(self):
        resp = self.client.get("/liveness")
        self.assertEqual(resp.status_code, 302)
        location = resp.headers["Location"]
        self.assertIn("liveness.html", location)
        page = self.client.get(location)
        self.assertEqual(page.status_code, 200)
        self.assertIn(b"getUserMedia", page.data)

    def test_challenge_returns_a_signed_sequence(self):
        resp = self.client.post("/liveness/challenge", json={})
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertEqual(len(body["colors"]), 6)
        self.assertIn("challenge", body)
        self.assertGreater(body["expires_at"], 0)

    def test_verify_accepts_frames_of_a_screen_lit_face(self):
        challenge = self.client.post("/liveness/challenge", json={}).get_json()
        colors = [tuple(item["rgb"]) for item in challenge["colors"]]
        frames = [
            {"phase": phase, "img": self.to_data_url(make_frame(lit_skin(color)))}
            for phase, color in enumerate(colors)
            for _ in range(3)
        ]
        with patch.object(liveness.detection, "detect_faces", detect_faces_with_synth_face):
            resp = self.client.post(
                "/liveness/verify", json={"challenge": challenge["challenge"], "frames": frames}
            )
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertTrue(body["is_real"])
        self.assertIsNone(body["reject_reason"])

    @staticmethod
    def frames_for(challenge: Dict[str, Any]) -> List[Dict[str, Any]]:
        colors = [tuple(item["rgb"]) for item in challenge["colors"]]
        return [
            {"phase": phase, "img": TestLivenessApi.to_data_url(make_frame(lit_skin(color)))}
            for phase, color in enumerate(colors)
            for _ in range(challenge["frames_per_phase"])
        ]

    def test_verify_returns_the_antispoof_signal_separately(self):
        challenge = self.client.post("/liveness/challenge", json={}).get_json()
        with patch.object(
            liveness.detection, "detect_faces", detect_faces_with_synth_face
        ), patch.object(liveness.modeling, "build_model", return_value=FakeFasnet([(True, 0.9)])):
            resp = self.client.post(
                "/liveness/verify",
                json={
                    "challenge": challenge["challenge"],
                    "frames": self.frames_for(challenge),
                    "anti_spoofing": True,
                },
            )
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertTrue(body["is_real"])
        self.assertEqual(body["antispoofing"]["is_real"], True)
        self.assertEqual(body["antispoofing"]["antispoof_score"], 0.9)

    def test_antispoof_signal_is_absent_unless_asked_for(self):
        challenge = self.client.post("/liveness/challenge", json={}).get_json()
        resp = self.client.post(
            "/liveness/verify",
            json={"challenge": challenge["challenge"], "frames": self.frames_for(challenge)},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertNotIn("antispoofing", resp.get_json())

    def test_verify_rejects_a_forged_challenge(self):
        frames = [{"phase": 0, "img": self.to_data_url(make_frame((168, 132, 116)))}]
        resp = self.client.post(
            "/liveness/verify", json={"challenge": "forged.body", "frames": frames}
        )
        self.assertEqual(resp.status_code, 400)

    def test_verify_rejects_an_out_of_range_phase(self):
        challenge = self.client.post("/liveness/challenge", json={}).get_json()
        frames = [{"phase": 99, "img": self.to_data_url(make_frame((168, 132, 116)))}]
        resp = self.client.post(
            "/liveness/verify", json={"challenge": challenge["challenge"], "frames": frames}
        )
        self.assertEqual(resp.status_code, 400)

    def test_verify_requires_a_json_body(self):
        resp = self.client.post("/liveness/verify", data="challenge=x")
        self.assertEqual(resp.status_code, 400)


if __name__ == "__main__":
    unittest.main()
