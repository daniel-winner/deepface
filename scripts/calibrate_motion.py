"""
Run live motion liveness trials against a webcam and print the metrics the thresholds are
decided from.

    PYTHONPATH=. python scripts/calibrate_motion.py --trials 5 --difficulty medium

Run it from the repository root, or with deepface installed into the interpreter.

Each trial issues a real challenge, asks the camera for its actions and lets the analyzer
judge what came back. The summary separates the metrics of the actions that passed from the
ones that did not: a threshold that sits between the two groups is doing its job, and one
that does not separate them needs retuning for your camera and lighting.

The signs the analyzer reports are in the uploaded frame's image coordinates, so this script
shows the direction in the raw camera image and tells you which way to turn your head for a
mirrored preview: a positive yaw means turn to your own right, a positive pitch means lift
your chin.
"""

# built-in dependencies
import argparse
import time
from typing import Any, Dict, List, Sequence

# 3rd party dependencies
import cv2

# project dependencies
from deepface.modules import motion
from deepface.modules.pose import extract_pose

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
SETTLE_SECONDS = 0.7
CAPTURE_INTERVAL = 0.18
# A blink is one to a few frames long, so at the general interval it can fall entirely between
# two captures and the action fails for no reason the performer can act on. The demo page
# samples it the same way, and calibration has to match or it measures a stricter challenge.
BLINK_CAPTURE_INTERVAL = 0.07

# how the prompt reads for each action and sign, in the raw camera image's coordinates
PROMPTS: Dict[str, Dict[str, str]] = {
    "turn": {"1": "向右转头（你的右边）", "-1": "向左转头（你的左边）"},
    "nod": {"1": "抬头", "-1": "低头"},
    "open_mouth": {"0": "张大嘴，再合上"},
    "blink": {"0": "眨一次眼"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=5, help="how many challenges to run")
    parser.add_argument("--difficulty", default=motion.DEFAULT_DIFFICULTY,
                        choices=sorted(motion.MOTION_DIFFICULTIES))
    parser.add_argument("--camera", type=int, default=0, help="webcam index")
    parser.add_argument("--series", action="store_true",
                        help="print the per frame measurements behind each verdict")
    return parser.parse_args()


def series_line(item: Dict[str, Any], frames: Sequence[Any]) -> str:
    """
    Every frame's measurement of the field the action is judged on.

    A peak on its own cannot tell a motion that was too small from one that went the wrong way
    or from one that fell outside the capture window, and those three need different fixes.
    Reading the series says which of them happened: a run of values that never leaves zero means
    the motion was not captured, values that go the wrong way mean the direction was, and values
    that climb and stop short mean the requirement was simply too large.
    """
    field = motion.ACTION_FIELDS[item["action"]]
    cells = []
    for frame in frames:
        pose = extract_pose(frame)
        if pose is None:
            cells.append("    n/a")
        elif item["action"] == motion.BLINK:
            cells.append(f"{pose.eye_a_open:.2f}/{pose.eye_b_open:.2f}")
        else:
            cells.append(f"{getattr(pose, field):6.2f}")
    return "      " + field + ": " + " ".join(cells)


def open_camera(index: int) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(index)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    if not capture.isOpened():
        raise SystemExit(f"cannot open camera {index}")
    for _ in range(5):
        capture.read()
    return capture


def run_trial(
    capture: cv2.VideoCapture,
    trial: int,
    difficulty: str,
    show_series: bool = False,
) -> List[Dict[str, Any]]:
    """Perform one challenge on camera and return the analyzer's per action reports."""
    challenge = motion.issue_challenge(secret="calibration", difficulty=difficulty)
    print(f"\n--- trial {trial} ({difficulty}) ---")
    frames: List[List[Any]] = [[] for _ in challenge["actions"]]

    for item in challenge["actions"]:
        prompt = PROMPTS[item["action"]][str(item["sign"])]
        print(f"  {prompt} …", end="", flush=True)
        time.sleep(SETTLE_SECONDS)
        for _ in range(challenge["frames_per_action"]):
            ok, frame = capture.read()
            if ok and frame is not None:
                frames[item["index"]].append(frame)
            time.sleep(
                BLINK_CAPTURE_INTERVAL if item["action"] == motion.BLINK else CAPTURE_INTERVAL
            )
        print(" captured")
        if show_series:
            print(series_line(item, frames[item["index"]]))

    result = motion.analyze_motion_liveness(
        action_frames=frames, actions=challenge["actions"], difficulty=difficulty
    )
    for report in result["actions"]:
        print(
            f"    {report['action']:<10} sign {report['sign']:>2}  "
            f"peak {report['peak']:>7.3f}  residual {report['residual']:>6.3f}  "
            f"hold {report['hold_frames']:>2}  score {report['score']:.3f}  "
            f"{'PASS' if report['passed'] else 'FAIL ' + str(report['reason'])}"
        )
    print(f"    verdict {'live' if result['is_real'] else 'rejected'} "
          f"({result['actions_used']}/{result['actions_requested']}, score {result['score']})")
    return result["actions"]


def spread(items: List[float]) -> str:
    """The range a metric covers, or a dash when the group is empty."""
    if not items:
        return "        -       "
    return f"{min(items):7.3f} .. {max(items):7.3f}"


def summarize(reports: List[Dict[str, Any]]) -> None:
    """Print how far the passing and failing actions sit apart, per metric."""
    print("\n=== separation between passed and failed ===")
    passed = [item for item in reports if item["passed"]]
    failed = [item for item in reports if not item["passed"]]
    for metric in ("peak", "residual", "hold_frames", "score"):
        values = [float(item[metric]) for item in passed]
        misses = [float(item[metric]) for item in failed]
        print(f"  {metric:<12} passed {spread(values)}   failed {spread(misses)}")
    print("\nA threshold that falls between the two ranges separates real motions from the rest.")


def main() -> None:
    args = parse_args()
    capture = open_camera(args.camera)
    reports: List[Dict[str, Any]] = []
    try:
        for trial in range(1, args.trials + 1):
            reports.extend(run_trial(capture, trial, args.difficulty, args.series))
    finally:
        capture.release()
    summarize(reports)


if __name__ == "__main__":
    main()
