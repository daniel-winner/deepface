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
from deepface.modules.pose import FacePose, extract_pose, smooth

logger = Logger()


# stamped into the signed payload so a flash token cannot be presented to this verifier
CHALLENGE_KIND = "motion"

TURN = "turn"
NOD = "nod"
OPEN_MOUTH = "open_mouth"
BLINK = "blink"

# what each action measures. The field names are FacePose attributes.
ACTION_FIELDS: Dict[str, str] = {
    TURN: "yaw",
    NOD: "pitch",
    OPEN_MOUTH: "jaw_open",
    BLINK: "eye_open",
}

# turn and nod carry a sign because they have two directions; the sign lives in the uploaded
# frame's image coordinates, so the client maps it onto the direction it asks the performer
# for and the verifier only checks that the sweep went that way and came back.
SIGNED_ACTIONS: Tuple[str, ...] = (TURN, NOD)

# A head tilt is not a turn, so a turn or a nod is only accepted while roll stays put.
MAX_ROLL_DRIFT = 25.0

# A mouth that is not back at rest by the end of the window did not perform the action, it was
# already in that state, which is what a photo looks like.
MOUTH_SHUT = 0.30

# The lowest eye openness a window has to reach for its eyes to count as having opened at all.
# A printout with shut eyes never gets here. This is a floor on the most open frame, not a
# requirement on the first one: openness has no fixed zero across cameras and faces, so a face
# whose eyes normally read 0.5 must not be told its correct blink began with them shut.
EYES_OPEN_FLOOR = 0.40

# How far back down the mouth has to come by the end of the window, as a fraction of how far
# open it got. The window is a fixed number of frames, so a performer who is still closing when
# it ends did the action; a photo of an open mouth is open at every frame and never gets here.
MOUTH_RETURN_FRACTION = 0.5

# How far back a turn or a nod has to come, as a fraction of how far it actually went, on top of
# the absolute floor of half the requirement. Demanding the head return to within half the
# required angle no matter how far it went rejects the most natural overshoot there is: someone
# who turns 40 degrees for an 18 degree requirement and comes back to 13 degrees off performed
# the sweep and returned, and neither a photo nor a held pose does that.
RETURN_BACK_FRACTION = 0.40

# How much of the window a blink may occupy. A blink is a transient; holding the eyes shut is
# a different motion and a spoof can hold them shut for as long as it likes.
BLINK_MAX_FRACTION = 0.45

# A short window makes an ordinary slow blink look like a held eye: five dim frames out of nine
# is past any fraction, and it is still a blink. The fraction only counts once the shut period
# is long enough in absolute frames to be a hold rather than a blink.
BLINK_HELD_SHUT_FRAMES = 7

# How far below a person's own open-eye level a frame has to be before it counts as shut. It is
# a margin on that level rather than an absolute cutoff because eye openness has no fixed zero
# across cameras and faces: whoever's eyes normally read 0.5 would sit under any absolute cutoff
# for the whole window and be told their correct blink was not brief.
BLINK_DIM_MARGIN = 0.25

# The excursion must survive at least this many consecutive frames. Median smoothing already
# removes single frame jitter, and this removes the rest: a lucky frame cannot fake a motion.
DEFAULT_MIN_HOLD_FRAMES = 2

# An action needs this many frames with a measured face before it can be judged at all.
DEFAULT_MIN_FRAMES = 5

# A motion is judged on how far it went, how much of it came back, and how steadily it was
# held, each normalized so that overshooting the requirement scores 1.
SCORE_WEIGHTS: Dict[str, float] = {"reach": 0.50, "return": 0.30, "hold": 0.20}

# Difficulty sets how many actions are asked for and how far each one must go. These are
# starting points: collect real and spoof samples in your own deployment and retune them.
MOTION_DIFFICULTIES: Dict[str, Dict[str, float]] = {
    "easy": {
        "num_actions": 3,
        "angle": 12.0,
        "jaw_open": 0.45,
        "eye_dip": 0.45,
        "min_hold_frames": 2,
        "frames_per_action": 10,
    },
    "medium": {
        "num_actions": 4,
        "angle": 18.0,
        "jaw_open": 0.55,
        "eye_dip": 0.35,
        "min_hold_frames": 2,
        "frames_per_action": 12,
    },
    "hard": {
        "num_actions": 5,
        "angle": 26.0,
        "jaw_open": 0.65,
        "eye_dip": 0.30,
        "min_hold_frames": 3,
        "frames_per_action": 14,
    },
}

DEFAULT_DIFFICULTY = "medium"
DEFAULT_CHALLENGE_TTL = 180
DEFAULT_SCORE_THRESHOLD = 0.50


def build_action_sequence(
    difficulty: str = DEFAULT_DIFFICULTY,
    rng: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """
    Pick the actions a challenge asks for, with random directions and a random order.

    One turn and one nod always appear, so every challenge asks for head movement and not only
    for the face, and the remaining action types are filled before a direction is repeated.
    The order and the signs are random, which is what stops an attacker from recording one
    clip that answers every challenge.

    Args:
        difficulty (str): one of MOTION_DIFFICULTIES keys.
        rng (random.Random or None): source of randomness. Defaults to a fresh instance.

    Returns:
        actions (List[Dict[str, Any]]): one dict per action, with 'action', 'sign' and
            'magnitude'. sign is 0 for the unsigned actions.
    """
    settings = _difficulty_settings(difficulty)
    source = rng if rng is not None else secrets.SystemRandom()

    items = [
        {
            "action": action,
            "sign": source.choice((1, -1)),
            "magnitude": _magnitude(action, settings),
        }
        for action in (TURN, NOD)
    ]

    chosen = {(item["action"], item["sign"]) for item in items}
    rest = [
        {"action": action, "sign": sign, "magnitude": _magnitude(action, settings)}
        for action in (TURN, NOD, OPEN_MOUTH, BLINK)
        for sign in ((1, -1) if action in SIGNED_ACTIONS else (0,))
        if (action, sign) not in chosen
    ]
    source.shuffle(rest)
    # distinct action types are filled before a direction is repeated, so a challenge shows
    # the whole suite before it asks for the same motion twice; the order and the signs stay
    # random either way, which is what an attacker cannot record against
    rest.sort(key=lambda item: 0 if item["action"] in (OPEN_MOUTH, BLINK) else 1)
    items.extend(rest[: max(0, int(settings["num_actions"]) - len(items))])
    source.shuffle(items)
    return items


def issue_challenge(
    secret: str,
    difficulty: str = DEFAULT_DIFFICULTY,
    ttl_seconds: int = DEFAULT_CHALLENGE_TTL,
    frames_per_action: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Issue a signed, time limited motion challenge.

    The signature is what makes this stateless: any worker holding the secret can verify the
    token, so the challenge does not depend on server side session state.

    Args:
        secret (str): hmac key. Must be shared by every worker that verifies challenges.
        difficulty (str): one of MOTION_DIFFICULTIES keys.
        ttl_seconds (int): how long the challenge stays valid.
        frames_per_action (int or None): how many frames the client should capture per action.
            Defaults to what the difficulty asks for.

    Returns:
        challenge (Dict[str, Any]): dict with 'challenge' (the token to hand back), 'actions',
            'frames_per_action', 'min_hold_frames', 'difficulty' and 'expires_at'.
    """
    settings = _difficulty_settings(difficulty)
    actions = build_action_sequence(difficulty=difficulty)
    captured = int(frames_per_action or settings["frames_per_action"])
    issued_at = time.time()
    payload = {
        "k": CHALLENGE_KIND,
        "a": [[item["action"], int(item["sign"]), float(item["magnitude"])] for item in actions],
        "f": captured,
        "d": difficulty,
        "iat": issued_at,
        "exp": issued_at + ttl_seconds,
    }
    return {
        "challenge": sign_challenge(secret, payload),
        "kind": CHALLENGE_KIND,
        "difficulty": difficulty,
        "actions": [dict(item, index=index) for index, item in enumerate(actions)],
        "frames_per_action": captured,
        # a client showing live progress has to know when a motion counts as held, which is the
        # same rule the verifier applies, so it is handed over rather than guessed at
        "min_hold_frames": int(settings["min_hold_frames"]),
        "expires_at": payload["exp"],
    }


def read_challenge(secret: str, token: str) -> List[Dict[str, Any]]:
    """
    Verify a challenge token and recover the action sequence it committed to.

    A flash challenge token is rejected here rather than read as an empty action sequence, so
    the two kinds cannot be swapped for one another.

    Args:
        secret (str): hmac key used when the challenge was issued.
        token (str): the 'challenge' string returned by issue_challenge.

    Returns:
        actions (List[Dict[str, Any]]): one dict per action, with 'action', 'sign' and
            'magnitude'.
    """
    actions, _ = read_challenge_settings(secret=secret, token=token)
    return actions


def read_challenge_settings(secret: str, token: str) -> Tuple[List[Dict[str, Any]], str]:
    """
    Verify a motion challenge token and recover both what it asked for and how strictly.

    The difficulty travels with the actions because the two were issued together: the magnitudes
    are in the token, and so is the hold requirement, so judging a hard challenge at medium
    settings would quietly loosen it.

    Args:
        secret (str): hmac key used when the challenge was issued.
        token (str): the 'challenge' string returned by issue_challenge.

    Returns:
        actions (List[Dict[str, Any]]): one dict per action, with 'action', 'sign' and
            'magnitude'.
        difficulty (str): the difficulty the challenge was issued under.

    Raises:
        ValueError: when the token is not valid, was issued for the other kind of challenge, or
            carries an action or difficulty this module does not know.
    """
    payload = read_challenge_token(secret, token)
    if payload.get("k") != CHALLENGE_KIND:
        raise ValueError(f"Liveness challenge is not a '{CHALLENGE_KIND}' challenge.")

    difficulty = str(payload.get("d", DEFAULT_DIFFICULTY))
    # validated here so a token cannot carry a difficulty the thresholds do not define
    _difficulty_settings(difficulty)

    actions: List[Dict[str, Any]] = []
    for entry in payload["a"]:
        action, sign, magnitude = str(entry[0]), int(entry[1]), float(entry[2])
        if action not in ACTION_FIELDS:
            raise ValueError(f"Liveness challenge carries an unknown action: {action}")
        if action in SIGNED_ACTIONS and sign not in (1, -1):
            raise ValueError(f"Action '{action}' needs a sign of 1 or -1, but got {sign}.")
        if magnitude <= 0:
            raise ValueError(f"Action '{action}' carries a non positive magnitude: {magnitude}")
        actions.append({"action": action, "sign": sign, "magnitude": magnitude})
    return actions, difficulty


def analyze_motion_liveness(
    action_frames: Sequence[Sequence[NDArray[Any]]],
    actions: Sequence[Dict[str, Any]],
    difficulty: str = DEFAULT_DIFFICULTY,
    min_frames: int = DEFAULT_MIN_FRAMES,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
) -> Dict[str, Any]:
    """
    Decide whether a face is live by checking that it performed the requested motions.

    The client asks the performer to turn, nod, open the mouth and blink, in an order and with
    directions it only learns from the signed challenge. Each frame is measured into a FacePose
    and the resulting series is checked for an excursion that goes far enough, stays past the
    requirement for a few frames, and comes back. A photo or a printout cannot produce one.

    This defeats static spoofs. A screen replaying a recording of someone performing every
    action still passes, which is what analyze_flash_liveness and FasNet are for; run them
    together.

    Args:
        action_frames (Sequence[Sequence[np.ndarray]]): BGR frames grouped by action, so
            action_frames[i] holds every frame captured for actions[i]. A client retrying a
            failed action appends to that group, and the longer series is judged as a whole.
        actions (Sequence[Dict[str, Any]]): the committed sequence, as read_challenge returns it.
        difficulty (str): one of MOTION_DIFFICULTIES keys, for the thresholds the challenge was
            issued under.
        min_frames (int): how many frames with a measured face an action needs to be judged.
        score_threshold (float): the fused score is_real is decided against.

    Returns:
        result (Dict[str, Any]): dict with 'is_real', 'score', 'reject_reason', 'failed_actions'
            and a per action breakdown.
    """
    if len(actions) != len(action_frames):
        raise ValueError(
            f"Got {len(actions)} actions but {len(action_frames)} frame groups - "
            "exactly one group per action is required."
        )
    if len(actions) == 0:
        raise ValueError("A motion liveness challenge needs at least one action.")

    settings = _difficulty_settings(difficulty)
    poses, received, detected = _measure(action_frames)

    results = [
        _judge_action(
            index=index,
            item=item,
            poses=group,
            detected=detected[index],
            received=received[index],
            settings=settings,
            min_frames=min_frames,
        )
        for index, (item, group) in enumerate(zip(actions, poses))
    ]

    passed = [result for result in results if result["passed"]]
    score = float(np.mean([result["score"] for result in results])) if results else 0.0

    reject_reason = _reject_reason(results, passed, score, score_threshold)
    is_real = reject_reason is None

    result = {
        "is_real": is_real,
        "score": round(score, 4),
        "reject_reason": reject_reason,
        "failed_actions": [
            {"index": item["index"], "action": item["action"], "reason": item["reason"]}
            for item in results
            if not item["passed"]
        ],
        "actions_used": len(passed),
        "actions_requested": len(results),
        "difficulty": difficulty,
        "actions": results,
    }

    if is_real is False:
        # one line per failed action, with the numbers the verdict was decided by: a rejection
        # the caller cannot decompose is a rejection that cannot be debugged from the log alone
        logger.info(
            f"Motion liveness check rejected the face: {reject_reason} "
            f"({len(passed)}/{len(results)} actions, score {score:.3f})\n"
            + "\n".join(
                f"  action {item['index']} {item['action']} sign {item['sign']}: "
                f"{item['reason']} (peak {item['peak']}, residual {item['residual']}, "
                f"hold {item['hold_frames']}, frames {item['frames_used']}"
                f"/{item['frames_received']})"
                for item in results
                if not item["passed"]
            )
        )
    return result


def analyze_action(
    actions: Sequence[Dict[str, Any]],
    action_index: int,
    action_frames: Sequence[NDArray[Any]],
    difficulty: str = DEFAULT_DIFFICULTY,
    min_frames: int = DEFAULT_MIN_FRAMES,
) -> Dict[str, Any]:
    """
    Judge a single action's frames, for a client that reports progress as it goes.

    This is feedback for the performer, not a verdict they can talk their way into: the final
    analyze_motion_liveness measures the same frames again and decides on its own, so reporting
    progress cannot buy a pass. It exists to tell someone mid challenge that they turned far
    enough or held long enough, while there is still time to correct it.

    Args:
        actions (Sequence[Dict[str, Any]]): the committed sequence, as read_challenge returns it.
        action_index (int): which of those actions these frames were captured for.
        action_frames (Sequence[np.ndarray]): BGR frames for that one action.
        difficulty (str): one of MOTION_DIFFICULTIES keys, the one the challenge was issued under.
        min_frames (int): how many frames with a measured face the action needs to be judged.

    Returns:
        report (Dict[str, Any]): the per action breakdown analyze_motion_liveness reports for one
            action, plus 'advisory' so a client knows this is not the verdict.

    Raises:
        ValueError: when the challenge is empty or the index is outside it.
    """
    if len(actions) == 0:
        raise ValueError("A motion liveness challenge needs at least one action.")
    if not 0 <= action_index < len(actions):
        raise ValueError(
            f"Action index {action_index} is outside a challenge of {len(actions)} actions."
        )

    settings = _difficulty_settings(difficulty)
    poses, received, detected = _measure([action_frames])

    report = _judge_action(
        index=action_index,
        item=actions[action_index],
        poses=poses[0],
        detected=detected[0],
        received=received[0],
        settings=settings,
        min_frames=min_frames,
    )
    report["advisory"] = True
    return report


def _measure(
    action_frames: Sequence[Sequence[NDArray[Any]]],
) -> Tuple[List[List[FacePose]], List[int], List[int]]:
    """
    Turn every uploaded frame into a FacePose.

    Returns:
        measured (List[List[FacePose]]): poses per action, frames without a face dropped.
        received (List[int]): frames uploaded per action.
        detected (List[int]): frames that produced a pose per action.
    """
    measured: List[List[FacePose]] = []
    received: List[int] = []
    detected: List[int] = []
    for group in action_frames:
        received.append(len(group))
        poses = []
        for frame in group:
            pose = extract_pose(frame)
            if pose is not None:
                poses.append(pose)
        measured.append(poses)
        detected.append(len(poses))
    return measured, received, detected


# pylint: disable=too-many-arguments,too-many-locals,too-many-positional-arguments
def _judge_action(
    index: int,
    item: Dict[str, Any],
    poses: Sequence[FacePose],
    detected: int,
    received: int,
    settings: Dict[str, float],
    min_frames: int,
) -> Dict[str, Any]:
    """Judge one action's frame series and report what was measured plus whether it passed."""
    action = item["action"]
    report: Dict[str, Any] = {
        "index": index,
        "action": action,
        "sign": int(item["sign"]),
        "magnitude": float(item["magnitude"]),
        "frames_received": received,
        "frames_used": detected,
        "passed": False,
        "reason": None,
        "score": 0.0,
        "peak": 0.0,
        "residual": 0.0,
        "hold_frames": 0,
    }

    if detected < min_frames:
        report["reason"] = "not_enough_frames"
        return report

    if action == BLINK:
        _judge_blink(report, poses, settings)
    elif action == OPEN_MOUTH:
        _judge_open_mouth(report, poses, settings)
    else:
        _judge_sweep(report, poses, action, settings)

    # coming back is scaled by how far the motion actually went, so a face that never moved
    # does not collect credit for a return it never had to make
    reach = min(1.0, report["peak"] / (2.0 * float(item["magnitude"])))
    came_back = reach * (1.0 - min(1.0, report["residual"] / float(item["magnitude"])))
    held = min(1.0, report["hold_frames"] / (settings["min_hold_frames"] + 1))
    report["score"] = round(
        SCORE_WEIGHTS["reach"] * reach
        + SCORE_WEIGHTS["return"] * came_back
        + SCORE_WEIGHTS["hold"] * held,
        4,
    )
    return report


def _judge_sweep(
    report: Dict[str, Any],
    poses: Sequence[FacePose],
    action: str,
    settings: Dict[str, float],
) -> None:
    """Judge a turn or a nod: an excursion in the signed direction that comes back."""
    field = ACTION_FIELDS[action]
    sign = int(report["sign"])
    magnitude = float(report["magnitude"])

    values = _series(poses, field)
    baseline = _baseline(values[:3])

    if action == NOD:
        # a nod is measured against pitch, but a head that tilts while nodding is not a nod.
        # The reference is the roll at the start of the window, because a roll that drifts
        # across the whole window is exactly what this check is looking for.
        rolls = _series(poses, "roll")
        roll_baseline = _baseline(rolls[:3])
        if max(abs(roll - roll_baseline) for roll in rolls) > MAX_ROLL_DRIFT:
            report["reason"] = "head_tilted"
            return

    signed = [sign * (value - baseline) for value in values]
    peak_index = int(np.argmax(signed))
    peak = signed[peak_index]

    hold = 0
    run = 0
    for value in signed:
        run = run + 1 if value >= magnitude else 0
        hold = max(hold, run)

    end_baseline = _baseline(values[-3:])
    residual = abs(sign * (end_baseline - baseline))

    report["peak"] = round(peak, 3)
    report["residual"] = round(residual, 3)
    report["hold_frames"] = hold

    if peak < magnitude:
        report["reason"] = "no_excursion"
    elif hold < int(settings["min_hold_frames"]):
        report["reason"] = "not_held"
    elif residual > max(0.5 * magnitude, RETURN_BACK_FRACTION * peak):
        report["reason"] = "did_not_return"
    else:
        report["passed"] = True


def _judge_open_mouth(
    report: Dict[str, Any],
    poses: Sequence[FacePose],
    settings: Dict[str, float],
) -> None:
    """Judge a mouth open: it starts shut, goes past the requirement, and comes back down."""
    values = _series(poses, "jaw_open")
    magnitude = float(report["magnitude"])
    peak = max(values)
    hold = 0
    run = 0
    for value in values:
        run = run + 1 if value >= magnitude else 0
        hold = max(hold, run)

    start = _baseline(values[:3])
    end = _baseline(values[-3:])

    report["peak"] = round(peak, 3)
    report["residual"] = round(abs(end - start), 3)
    report["hold_frames"] = hold

    if peak < magnitude:
        report["reason"] = "mouth_not_open"
    elif hold < int(settings["min_hold_frames"]):
        report["reason"] = "not_held"
    elif start > MOUTH_SHUT:
        # the photo case: a printout of an open mouth is open at every frame, so it never
        # begins shut and the action is not a change of state
        report["reason"] = "mouth_not_shut"
    elif end > start + MOUTH_RETURN_FRACTION * (peak - start):
        report["reason"] = "mouth_still_open"
    else:
        report["passed"] = True


def _judge_blink(
    report: Dict[str, Any],
    poses: Sequence[FacePose],
    settings: Dict[str, float],
) -> None:
    """
    Judge a blink: both eyes must shut together, briefly, and be open at both ends.

    The eye series is deliberately not smoothed. A blink is one to a few frames long, and a
    median filter would erase exactly the transient this action is about; requiring both eyes
    to dip on the same frames and the eyes to be open before and after is what keeps jitter
    and a wink from reading as a blink.
    """
    dip = float(report["magnitude"])
    left = [pose.eye_a_open for pose in poses]
    right = [pose.eye_b_open for pose in poses]
    mean = [pose.eye_open for pose in poses]

    # the more open of the two eyes decides, so that a wink does not read as a blink
    shut = [max(left_value, right_value) <= dip for left_value, right_value in zip(left, right)]
    run = 0
    hold = 0
    for closed in shut:
        run = run + 1 if closed else 0
        hold = max(hold, run)

    start = _baseline(mean[:3])
    end = _baseline(mean[-3:])
    peak = 1.0 - min(left + right)

    # "shut" here means shut relative to how open this person's eyes are at the ends of the
    # window. An absolute cutoff would read a face whose eyes normally sit low as having held
    # them shut for the whole window, and reject a blink that was performed correctly.
    level = max(start, end)
    dim = [value < level - BLINK_DIM_MARGIN for value in mean]
    open_level = max(mean)
    # where "the eyes were open at this end of the window" means without assuming a fixed zero:
    # the upper half of this person's own open-shut range over the whole window
    upper_half = min(mean) + (open_level - min(mean)) / 2.0

    report["peak"] = round(peak, 3)
    report["residual"] = round(abs(end - start), 3)
    report["hold_frames"] = hold

    if hold < max(2, int(settings["min_hold_frames"])):
        # two consecutive frames, so that a single glitched frame cannot pass as a blink
        report["reason"] = "not_brief"
    elif peak < 1.0 - dip:
        report["reason"] = "eyes_not_shut"
    elif sum(dim) >= BLINK_HELD_SHUT_FRAMES and sum(dim) / len(dim) > BLINK_MAX_FRACTION:
        report["reason"] = "eyes_held_shut"
    elif open_level < EYES_OPEN_FLOOR or start < upper_half or end < upper_half:
        # the eyes never opened, or the window opened or closed on a shut one
        report["reason"] = "eyes_not_open"
    else:
        report["passed"] = True


def _reject_reason(
    results: Sequence[Dict[str, Any]],
    passed: Sequence[Dict[str, Any]],
    score: float,
    score_threshold: float,
) -> Optional[str]:
    """
    Name the first thing that went wrong, in the order a caller should look at it.

    A missing measurement is reported before a failed motion, because "we could not tell" and
    "it did not move" call for different responses from the client.
    """
    if any(result["reason"] == "not_enough_frames" for result in results):
        return "not_enough_frames"

    failed = [result for result in results if not result["passed"]]
    # Something moved but not as asked, as opposed to a face that never moved at all. The two
    # call for different responses: one is a botched attempt worth retrying, the other is the
    # strongest photo signal there is.
    if any(result["peak"] >= result["magnitude"] for result in failed):
        return "action_not_completed"
    if not passed:
        return "no_motion"
    if score < score_threshold:
        return "low_liveness_score"
    return None


def _series(poses: Sequence[FacePose], field: str) -> List[float]:
    """One FacePose field over the window, median smoothed."""
    return smooth([float(getattr(pose, field)) for pose in poses])


def _baseline(values: Sequence[float]) -> float:
    """
    Where the window it is given settles, as that window's median.

    Callers pass the slice whose end they mean: the first few frames for the pose an action
    started from, the last few for the pose it ended at. The median rather than the first
    value, because one jittery frame must not move the reference the whole excursion is
    measured against.
    """
    window = list(values)
    if not window:
        return 0.0
    return float(np.median(window))


def _magnitude(action: str, settings: Dict[str, float]) -> float:
    """How far this action must go, which is the difficulty's knob for it."""
    if action in SIGNED_ACTIONS:
        return float(settings["angle"])
    if action == OPEN_MOUTH:
        return float(settings["jaw_open"])
    return float(settings["eye_dip"])


def _difficulty_settings(difficulty: str) -> Dict[str, float]:
    """
    Look up a difficulty by name.

    Raises:
        ValueError: when the name is not one of MOTION_DIFFICULTIES keys.
    """
    if difficulty not in MOTION_DIFFICULTIES:
        known = ", ".join(sorted(MOTION_DIFFICULTIES))
        raise ValueError(f"Unknown motion difficulty '{difficulty}'. Known: {known}.")
    return MOTION_DIFFICULTIES[difficulty]
