"""Motion liveness is judged on measured pose series, so the tests drive those directly."""

# built-in dependencies
import base64
import math
import random
import time
from typing import Any, Dict, List

# 3rd party dependencies
import cv2
import numpy as np
import pytest

# project dependencies
from deepface.api.src.modules.core import service
from deepface.commons import challenge_utils
from deepface.modules import liveness, motion
from deepface.modules.pose import FacePose

SECRET = "test-secret"


def pose(
    yaw: float = 0.0,
    pitch: float = 0.0,
    roll: float = 0.0,
    jaw_open: float = 0.0,
    eye_open: float = 0.9,
    eye_a_open: float = 0.9,
    eye_b_open: float = 0.9,
) -> FacePose:
    return FacePose(
        yaw=yaw,
        pitch=pitch,
        roll=roll,
        jaw_open=jaw_open,
        eye_open=eye_open,
        eye_a_open=eye_a_open,
        eye_b_open=eye_b_open,
    )


def frames_for(group_index: int, count: int) -> List[np.ndarray]:
    """Frames tagged with the action they belong to, in capture order."""
    return [np.full((8, 8, 3), group_index, dtype=np.uint8) for _ in range(count)]


def data_urls(group_index: int, count: int) -> List[str]:
    """The same tagged frames as base64, for the paths that go through image decoding."""
    ok, encoded = cv2.imencode(".png", np.full((8, 8, 3), group_index, dtype=np.uint8))
    assert ok
    return ["data:image/png;base64," + base64.b64encode(encoded.tobytes()).decode()] * count


def stub_script(monkeypatch: Any, groups: List[List[FacePose]]) -> None:
    """Serve one action's poses per group, advancing through the group on every frame."""
    position: Dict[int, int] = {}

    def fake_extract_pose(frame: np.ndarray, model: Any = None) -> FacePose:
        index = int(frame[0, 0, 0])
        group = groups[index]
        slot = position.get(index, 0)
        position[index] = slot + 1
        return group[min(slot, len(group) - 1)]

    monkeypatch.setattr(motion, "extract_pose", fake_extract_pose)


def sweep(field: str, sign: int, magnitude: float, frames: int = 12, peak: float = 1.6):
    """A smooth excursion past the requirement that comes back to where it started."""
    values = [
        sign * magnitude * peak * math.sin(math.pi * i / (frames - 1)) ** 2 for i in range(frames)
    ]
    return [pose(**{field: value}) for value in values]


def static(value: float = 4.0, frames: int = 12) -> List[FacePose]:
    """A photo: the head never moves, so nothing about it is a motion."""
    return [pose(yaw=value, pitch=value) for _ in range(frames)]


def blink(frames: int = 12, center: int = 6, width: int = 2, closed: float = 0.1):
    """Both eyes shut for `width` frames and open everywhere else."""
    out = []
    for i in range(frames):
        openness = closed if abs(i - center) < width else 0.9
        out.append(pose(eye_open=openness, eye_a_open=openness, eye_b_open=openness))
    return out


def mouth_open(frames: int = 12, center: int = 6, peak: float = 0.9) -> List[FacePose]:
    """A mouth that ramps up, holds past the requirement, and closes again."""
    return [pose(jaw_open=peak * max(0.0, 1 - abs(i - center) / 5)) for i in range(frames)]


def drift(field: str, sign: int, magnitude: float, frames: int = 12, peak: float = 1.6):
    """A head that swings past the requirement and stays there."""
    values = [sign * magnitude * peak * min(1.0, i / 4) for i in range(frames)]
    return [pose(**{field: value}) for value in values]


def tilt_nod(frames: int = 12, magnitude: float = 18.0) -> List[FacePose]:
    """A nod performed while the head tilts well over."""
    out = []
    for i in range(frames):
        pitch = -magnitude * 1.6 * math.sin(math.pi * i / (frames - 1)) ** 2
        roll = 0.0 if i < frames // 2 else 40.0
        out.append(pose(pitch=pitch, roll=roll))
    return out


def flick(field: str, sign: int, magnitude: float, hold: int = 2, frames: int = 12):
    """
    A head that clears the requirement for exactly `hold` frames and comes straight back.

    The median filter widens a two frame spike into two frames rather than more, so this is how
    a test asks for a specific hold length instead of guessing at one.
    """
    values = [0.0] * frames
    for i in range(2, 2 + hold):
        values[i] = sign * magnitude * 1.5
    return [pose(**{field: value}) for value in values]


def analyze(actions: List[Dict[str, Any]], groups: List[List[FacePose]], monkeypatch: Any):
    """Run the analyzer over scripted pose groups, one frame group per action."""
    stub_script(monkeypatch, groups)
    frames = [frames_for(index, len(group)) for index, group in enumerate(groups)]
    return motion.analyze_motion_liveness(frames, actions)


def action(name: str, sign: int = 0, magnitude: float = 18.0) -> Dict[str, Any]:
    return {"action": name, "sign": sign, "magnitude": magnitude}


def test_sequence_always_asks_for_head_movement():
    for difficulty in motion.MOTION_DIFFICULTIES:
        actions = motion.build_action_sequence(difficulty, rng=random.Random(11))
        asked = {item["action"] for item in actions}
        assert motion.TURN in asked
        assert motion.NOD in asked
        assert len(actions) == motion.MOTION_DIFFICULTIES[difficulty]["num_actions"]


def test_unsigned_actions_carry_no_sign():
    actions = motion.build_action_sequence("hard", rng=random.Random(3))
    for item in actions:
        if item["action"] in motion.SIGNED_ACTIONS:
            assert item["sign"] in (1, -1)
        else:
            assert item["sign"] == 0


def test_sequence_order_is_randomized():
    orders = set()
    for seed in range(40):
        actions = motion.build_action_sequence("medium", rng=random.Random(seed))
        orders.add(tuple(item["action"] for item in actions))
    assert len(orders) > 1


def test_challenge_round_trips():
    issued = motion.issue_challenge(SECRET, difficulty="medium", ttl_seconds=60)
    actions = motion.read_challenge(SECRET, issued["challenge"])
    assert actions == [
        {"action": item["action"], "sign": item["sign"], "magnitude": item["magnitude"]}
        for item in issued["actions"]
    ]
    assert issued["frames_per_action"] == motion.MOTION_DIFFICULTIES["medium"]["frames_per_action"]


def test_tampered_payload_is_rejected():
    issued = motion.issue_challenge(SECRET, difficulty="medium")
    body, _, signature = issued["challenge"].rpartition(".")
    tampered = body[:-4] + ("AAAA" if not body.endswith("AAAA") else "BBBB")
    with pytest.raises(ValueError, match="signature is invalid"):
        motion.read_challenge(SECRET, tampered + "." + signature)


def test_another_secret_is_rejected():
    issued = motion.issue_challenge(SECRET)
    with pytest.raises(ValueError, match="signature is invalid"):
        motion.read_challenge("a-different-secret", issued["challenge"])


def test_expired_token_is_rejected(monkeypatch):
    issued = motion.issue_challenge(SECRET, ttl_seconds=1)
    real_time = time.time
    monkeypatch.setattr(time, "time", lambda: real_time() + 10)
    with pytest.raises(ValueError, match="expired"):
        motion.read_challenge(SECRET, issued["challenge"])


def test_challenge_kinds_are_not_interchangeable():
    flash = liveness.issue_challenge(SECRET, num_phases=4)
    act = motion.issue_challenge(SECRET)

    with pytest.raises(ValueError, match="not a 'motion' challenge"):
        motion.read_challenge(SECRET, flash["challenge"])
    with pytest.raises(ValueError, match="not a 'flash' challenge"):
        liveness.read_challenge(SECRET, act["challenge"])


def test_unknown_difficulty_is_rejected():
    with pytest.raises(ValueError, match="Unknown motion difficulty"):
        motion.issue_challenge(SECRET, difficulty="impossible")


def test_malformed_action_is_rejected():
    now = time.time()
    payload = {
        "k": motion.CHALLENGE_KIND,
        "a": [["stretch", 1, 10.0]],
        "f": 5,
        "iat": now,
        "exp": now + 60,
    }
    with pytest.raises(ValueError, match="unknown action"):
        motion.read_challenge(SECRET, challenge_utils.sign_challenge(SECRET, payload))


FULL_SUITE = [
    action(motion.TURN, 1, 18.0),
    action(motion.NOD, -1, 18.0),
    action(motion.OPEN_MOUTH, 0, 0.55),
    action(motion.BLINK, 0, 0.35),
]

FULL_SUITE_POSES = [
    sweep("yaw", 1, 18.0),
    sweep("pitch", -1, 18.0),
    mouth_open(),
    blink(),
]


def test_a_live_performer_passes_the_whole_suite(monkeypatch):
    result = analyze(FULL_SUITE, FULL_SUITE_POSES, monkeypatch)
    assert result["is_real"] is True
    assert result["reject_reason"] is None
    assert [item["passed"] for item in result["actions"]] == [True] * 4
    assert result["actions_used"] == 4
    assert result["score"] > 0.5


def test_a_photo_produces_no_motion_at_all(monkeypatch):
    groups = [static(4.0), static(4.0), [pose(jaw_open=0.0)] * 12, [pose()] * 12]
    result = analyze(FULL_SUITE, groups, monkeypatch)
    assert result["is_real"] is False
    assert result["reject_reason"] == "no_motion"
    assert len(result["failed_actions"]) == 4
    assert result["score"] < 0.5


def test_a_mouth_that_was_already_open_fails(monkeypatch):
    groups = [[pose(jaw_open=0.9)] * 12]
    result = analyze([action(motion.OPEN_MOUTH, 0, 0.55)], groups, monkeypatch)
    assert result["actions"][0]["reason"] == "mouth_not_shut"
    assert result["reject_reason"] == "action_not_completed"


def test_a_wink_is_not_a_blink(monkeypatch):
    winking = [
        pose(
            eye_open=0.5 if abs(i - 6) < 2 else 0.9,
            eye_a_open=0.1 if abs(i - 6) < 2 else 0.9,
            eye_b_open=0.9,
        )
        for i in range(12)
    ]
    result = analyze([action(motion.BLINK, 0, 0.35)], [winking], monkeypatch)
    assert result["actions"][0]["reason"] == "not_brief"
    # one eye did move, so this is a botched attempt rather than a face that never moved
    assert result["reject_reason"] == "action_not_completed"


def test_a_blink_by_someone_whose_eyes_read_low_still_passes(monkeypatch):
    """Eye openness has no fixed zero across cameras, so "shut" is measured against the person."""
    poses = [pose(eye_open=0.58, eye_a_open=0.58, eye_b_open=0.58) for _ in range(12)]
    for index in (5, 6):
        poses[index] = pose(eye_open=0.1, eye_a_open=0.1, eye_b_open=0.1)
    result = analyze([action(motion.BLINK, 0, 0.35)], [poses], monkeypatch)
    assert result["actions"][0]["passed"] is True


def test_an_overshoot_passes(monkeypatch):
    """Turning well past the requirement is a sweep, however far the head ends up afterwards."""
    values = [0.0, 0.0, 8.0, 24.0, 40.0, 43.0, 40.0, 30.0, 22.0, 16.0, 12.0, 12.0]
    result = analyze([action(motion.TURN, 1, 18.0)], [[pose(yaw=v) for v in values]], monkeypatch)
    assert result["actions"][0]["passed"] is True


def test_a_window_that_opens_on_a_blink_still_counts(monkeypatch):
    """The eyes were open and then shut within the window, which is all a blink has to show."""
    poses = [pose(eye_open=0.15, eye_a_open=0.15, eye_b_open=0.15) for _ in range(2)]
    poses += [pose() for _ in range(4)]
    poses += blink(frames=6, center=3, width=1)
    result = analyze([action(motion.BLINK, 0, 0.35)], [poses], monkeypatch)
    assert result["actions"][0]["passed"] is True


def test_a_shut_eyes_photo_is_still_not_a_blink(monkeypatch):
    """The floor on the most open frame is what keeps a printout with shut eyes out."""
    poses = [pose(eye_open=0.2, eye_a_open=0.2, eye_b_open=0.2) for _ in range(12)]
    result = analyze([action(motion.BLINK, 0, 0.35)], [poses], monkeypatch)
    assert result["actions"][0]["reason"] == "eyes_not_open"


def test_a_slow_blink_in_a_short_window_is_not_a_held_eye(monkeypatch):
    """Five dim frames out of nine is past any fraction, and it is still a blink."""
    values = [0.9, 0.9, 0.5, 0.2, 0.2, 0.3, 0.3, 0.7, 0.9]
    poses = [pose(eye_open=v, eye_a_open=v, eye_b_open=v) for v in values]
    result = analyze([action(motion.BLINK, 0, 0.35)], [poses], monkeypatch)
    assert result["actions"][0]["passed"] is True


def test_holding_the_eyes_shut_is_not_a_blink(monkeypatch):
    """A spoof can keep its eyes shut, and the window has to say so in as many words."""
    poses = [pose(eye_open=0.9, eye_a_open=0.9, eye_b_open=0.9) for _ in range(12)]
    for index in range(3, 10):
        poses[index] = pose(eye_open=0.3, eye_a_open=0.3, eye_b_open=0.3)
    result = analyze([action(motion.BLINK, 0, 0.35)], [poses], monkeypatch)
    assert result["actions"][0]["reason"] == "eyes_held_shut"


def test_a_mouth_that_is_still_closing_passes(monkeypatch):
    """The window is a fixed number of frames, so finishing the close inside it is not the test."""
    values = [0.05, 0.05, 0.05, 0.4, 0.7, 0.85, 0.85, 0.7, 0.55, 0.45, 0.4, 0.38]
    result = analyze(
        [action(motion.OPEN_MOUTH, 0, 0.55)], [[pose(jaw_open=v) for v in values]], monkeypatch
    )
    assert result["actions"][0]["passed"] is True


def test_a_mouth_that_stays_open_passes(monkeypatch):
    """Opening the mouth is the action; whether it is closed again by the end is not judged."""
    values = [0.05, 0.05, 0.05, 0.4, 0.7] + [0.85] * 7
    result = analyze(
        [action(motion.OPEN_MOUTH, 0, 0.55)], [[pose(jaw_open=v) for v in values]], monkeypatch
    )
    assert result["actions"][0]["passed"] is True


def test_a_head_that_turns_and_stays_there_passes(monkeypatch):
    """A live face that turned and held the pose moved as much as one that turned and returned."""
    result = analyze([action(motion.TURN, 1, 18.0)], [drift("yaw", 1, 18.0)], monkeypatch)
    assert result["actions"][0]["passed"] is True
    assert result["is_real"] is True


def test_a_nod_with_a_tilt_is_still_a_nod(monkeypatch):
    """The pitch swept past the requirement, and a head that also tilted is still a live one."""
    result = analyze([action(motion.NOD, -1, 18.0)], [tilt_nod()], monkeypatch)
    assert result["actions"][0]["passed"] is True


def test_a_minimal_but_correct_performer_is_not_rejected_for_a_low_score(monkeypatch):
    """The score describes how well the actions were performed; it does not gate the verdict."""
    actions = [action(motion.TURN, 1, 18.0), action(motion.BLINK, 0, 0.35)]
    groups = [flick("yaw", 1, 18.0, hold=2), blink()]
    result = analyze(actions, groups, monkeypatch)
    assert result["is_real"] is True
    assert result["reject_reason"] is None


def test_too_few_measured_frames_is_reported_on_its_own(monkeypatch):
    groups = [sweep("yaw", 1, 18.0)[:2], FULL_SUITE_POSES[1], mouth_open(), blink()]
    result = analyze(FULL_SUITE, groups, monkeypatch)
    assert result["actions"][0]["reason"] == "not_enough_frames"
    assert result["reject_reason"] == "not_enough_frames"
    assert result["actions"][0]["frames_used"] == 2


def test_appending_a_retried_motion_to_a_failed_one_passes(monkeypatch):
    """A client that retries appends to the same action, and the longer series is judged."""
    groups = [static(4.0) + sweep("yaw", 1, 18.0)]
    result = analyze([action(motion.TURN, 1, 18.0)], groups, monkeypatch)
    assert result["actions"][0]["passed"] is True
    assert result["actions"][0]["frames_used"] == 24
    assert result["is_real"] is True


def test_a_group_without_any_face_is_not_judged(monkeypatch):
    def missing(frame, model=None):
        return None

    monkeypatch.setattr(motion, "extract_pose", missing)
    result = motion.analyze_motion_liveness(
        [frames_for(0, 12)], [action(motion.TURN, 1, 18.0)]
    )
    assert result["actions"][0]["frames_used"] == 0
    assert result["reject_reason"] == "not_enough_frames"


def test_mismatched_group_count_is_rejected(monkeypatch):
    stub_script(monkeypatch, FULL_SUITE_POSES)
    with pytest.raises(ValueError, match="exactly one group per action"):
        motion.analyze_motion_liveness([frames_for(0, 12)], FULL_SUITE)


def test_an_empty_challenge_is_rejected():
    with pytest.raises(ValueError, match="at least one action"):
        motion.analyze_motion_liveness([], [])


def signed(actions: List[Dict[str, Any]], difficulty: str = "medium", ttl: int = 60) -> str:
    """A motion token for a known sequence, so a test can ask about one action by index."""
    now = time.time()
    return challenge_utils.sign_challenge(
        SECRET,
        {
            "k": motion.CHALLENGE_KIND,
            "a": [[item["action"], item["sign"], item["magnitude"]] for item in actions],
            "f": 12,
            "d": difficulty,
            "iat": now,
            "exp": now + ttl,
        },
    )


def test_progress_agrees_with_the_full_analysis(monkeypatch):
    """The report a client sees mid challenge has to be the one the verdict ends up making."""
    actions = [action(motion.TURN, 1, 18.0), action(motion.BLINK, 0, 0.35)]
    groups = [sweep("yaw", 1, 18.0), blink()]
    frames = [frames_for(index, len(group)) for index, group in enumerate(groups)]

    stub_script(monkeypatch, groups)
    full = motion.analyze_motion_liveness(frames, actions)

    stub_script(monkeypatch, groups)
    progress = motion.analyze_action(actions, 0, frames[0])

    assert progress["advisory"] is True
    assert progress["passed"] is True
    assert progress["index"] == 0
    assert progress["peak"] == full["actions"][0]["peak"]
    assert progress["hold_frames"] == full["actions"][0]["hold_frames"]
    assert progress["score"] == full["actions"][0]["score"]


def test_progress_fails_a_photo_on_its_own(monkeypatch):
    stub_script(monkeypatch, [static()])
    report = motion.analyze_action([action(motion.TURN, 1, 18.0)], 0, frames_for(0, 12))
    assert report["passed"] is False
    assert report["reason"] == "no_excursion"
    assert report["advisory"] is True


def test_progress_without_enough_frames_says_so(monkeypatch):
    stub_script(monkeypatch, [sweep("yaw", 1, 18.0)])
    report = motion.analyze_action([action(motion.TURN, 1, 18.0)], 0, frames_for(0, 3))
    assert report["reason"] == "not_enough_frames"


def test_progress_rejects_an_index_outside_the_challenge():
    actions = [action(motion.TURN, 1, 18.0)]
    with pytest.raises(ValueError, match="outside a challenge"):
        motion.analyze_action(actions, 1, frames_for(0, 12))
    with pytest.raises(ValueError, match="outside a challenge"):
        motion.analyze_action(actions, -1, frames_for(0, 12))


def test_progress_rejects_an_empty_challenge():
    with pytest.raises(ValueError, match="at least one action"):
        motion.analyze_action([], 0, frames_for(0, 12))


def test_a_challenge_carries_the_difficulty_it_was_issued_under():
    issued = motion.issue_challenge(SECRET, difficulty="hard", ttl_seconds=60)
    actions, difficulty = motion.read_challenge_settings(SECRET, issued["challenge"])
    assert difficulty == "hard"
    assert len(actions) == len(issued["actions"])


def test_a_token_without_a_difficulty_is_read_as_the_default():
    now = time.time()
    token = challenge_utils.sign_challenge(
        SECRET,
        {
            "k": motion.CHALLENGE_KIND,
            "a": [["turn", 1, 18.0]],
            "f": 12,
            "iat": now,
            "exp": now + 60,
        },
    )
    _, difficulty = motion.read_challenge_settings(SECRET, token)
    assert difficulty == motion.DEFAULT_DIFFICULTY


def test_a_hard_challenge_is_judged_at_its_own_hold_requirement(monkeypatch):
    """Clearing the angle for two frames is enough at medium and short at hard."""
    actions = [action(motion.TURN, 1, 26.0)]
    frames = frames_for(0, 12)

    stub_script(monkeypatch, [flick("yaw", 1, 26.0, hold=2)])
    medium = motion.analyze_action(actions, 0, frames, difficulty="medium")
    stub_script(monkeypatch, [flick("yaw", 1, 26.0, hold=2)])
    hard = motion.analyze_action(actions, 0, frames, difficulty="hard")

    assert medium["passed"] is True
    assert hard["passed"] is False
    assert hard["reason"] == "not_held"


def test_service_progress_reports_one_action(monkeypatch):
    actions = [action(motion.TURN, 1, 18.0), action(motion.BLINK, 0, 0.35)]
    stub_script(monkeypatch, [sweep("yaw", 1, 18.0), blink()])
    frames = [{"action": 0, "img": url} for url in data_urls(0, 12)]

    result, status_code = service.liveness_progress(SECRET, signed(actions), 0, frames)

    assert status_code == 200
    assert result["advisory"] is True
    assert result["action"] == motion.TURN
    assert result["passed"] is True
    assert result["frames_used"] == 12


def test_service_progress_refuses_a_flash_token(monkeypatch):
    flash = liveness.issue_challenge(SECRET, num_phases=4)
    frames = [{"action": 0, "img": url} for url in data_urls(0, 6)]

    result, status_code = service.liveness_progress(SECRET, flash["challenge"], 0, frames)

    assert status_code == 400
    assert "motion" in result["error"]


def test_service_progress_needs_frames_for_the_action_it_was_asked_about(monkeypatch):
    actions = [action(motion.TURN, 1, 18.0), action(motion.BLINK, 0, 0.35)]
    stub_script(monkeypatch, [sweep("yaw", 1, 18.0), blink()])
    frames = [{"action": 1, "img": url} for url in data_urls(1, 12)]

    result, status_code = service.liveness_progress(SECRET, signed(actions), 0, frames)

    assert status_code == 400
    assert "No frames were given for action 0" in result["error"]


def test_service_antispoofing_scores_the_frames_it_is_given(monkeypatch):
    """The standalone endpoint groups the upload one frame per group, so the sampler spreads."""
    seen: Dict[str, Any] = {}

    def fake(phase_frames, detector_backend="opencv", max_frames=3, **kwargs):
        seen["groups"] = len(phase_frames)
        seen["max_frames"] = max_frames
        return {
            "is_real": True,
            "antispoof_score": 0.9,
            "frames_analyzed": 3,
            "frames_real": 3,
            "frames": [{"is_real": True, "score": 0.9}] * 3,
        }

    monkeypatch.setattr(liveness, "analyze_antispoofing", fake)

    result, status_code = service.liveness_antispoofing(data_urls(0, 9), max_frames=6)

    assert status_code == 200
    assert seen["groups"] == 9
    assert seen["max_frames"] == 6
    assert result["frames_analyzed"] == 3
    assert len(result["frames"]) == 3


def test_service_antispoofing_needs_frames():
    result, status_code = service.liveness_antispoofing([])
    assert status_code == 400
    assert "No frames were given" in result["error"]


def test_service_antispoofing_refuses_too_many_frames():
    result, status_code = service.liveness_antispoofing(
        data_urls(0, service.ANTISPOOF_MAX_FRAMES + 1)
    )
    assert status_code == 400
    assert "At most" in result["error"]


def test_service_progress_rejects_a_tampered_token(monkeypatch):
    actions = [action(motion.TURN, 1, 18.0)]
    token = signed(actions)
    body, _, signature = token.rpartition(".")
    tampered = body[:-4] + ("AAAA" if not body.endswith("AAAA") else "BBBB")
    frames = [{"action": 0, "img": url} for url in data_urls(0, 12)]

    result, status_code = service.liveness_progress(SECRET, tampered + "." + signature, 0, frames)

    assert status_code == 400
    assert "signature is invalid" in result["error"]
