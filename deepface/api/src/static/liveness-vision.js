/*
 * Browser side pose measurement for the motion liveness demo page.
 *
 * It mirrors deepface/modules/pose.py on purpose: the same Euler split of the landmarker's pose
 * matrix, the same landmark pairs for the mouth and the eyes, the same preference for a
 * blendshape over a geometric ratio, and the same field names. That is what lets the page show a
 * performer the numbers the server will judge later instead of a guess.
 *
 * Nothing here decides anything. The server re-measures the uploaded frames and issues the
 * verdict; this only drives the hints. A page that fails to load the runtime still captures and
 * verifies exactly as it did before, it just cannot measure while it does.
 */
(function (global) {
    "use strict";

    // mediapipe 1.4.0, the same major the python side runs on, so both read the same model
    const VERSION = "1.4.0";

    // The runtime is a few megabytes of wasm, and the mirrors are tried in order because not
    // every network reaches every host. The wasm files are loaded from whichever root answered,
    // so a root is never mixed with another.
    const RUNTIME_ROOTS = [
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@" + VERSION,
        "https://registry.npmmirror.com/@mediapipe/tasks-vision/" + VERSION + "/files",
        "https://unpkg.com/@mediapipe/tasks-vision@" + VERSION,
    ];

    // The api serves the weights it already holds for its own pose measurement, so the demo does
    // not depend on an outside host for them; the publisher's url is the fallback.
    const MODEL_URLS = [
        "/liveness/face_landmarker.task",
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/" +
            "float16/latest/face_landmarker.task",
    ];

    // The same landmark groups as deepface/models/pose/MediaPipeFaceLandmarker.py, named after
    // the side of the image they land on for a subject facing the camera.
    const EYE_A = { top: 159, bottom: 145, outer: 33, inner: 133 };
    const EYE_B = { top: 386, bottom: 374, outer: 263, inner: 362 };
    const UPPER_LIP = 13;
    const LOWER_LIP = 14;
    const MOUTH_A_CORNER = 61;
    const MOUTH_B_CORNER = 291;

    // The same openness thresholds, so a ratio lands on the same number here as it does server
    // side and a blendshape score overrides it the same way.
    const EYE_CLOSED = 0.12;
    const EYE_OPEN = 0.3;
    const JAW_CLOSED = 0.25;
    const JAW_OPEN = 0.65;

    // As in deepface/modules/motion.py: a head tilt is not a turn or a nod, a blink has to
    // survive more than one frame to count, and holding the eyes shut is a different motion.
    const MAX_ROLL_DRIFT = 25.0;
    const MIN_BLINK_HOLD = 2;
    const BLINK_MAX_FRACTION = 0.45;
    const BLINK_DIM_MARGIN = 0.25;
    // As in deepface/modules/motion.py: a short window makes an ordinary slow blink look like a
    // held eye, so the fraction only counts once the shut period is long enough in frames.
    const BLINK_HELD_SHUT_FRAMES = 7;
    // A head action is over once it has gone past the requirement, been held and come back to
    // the pose it started from. Waiting for that instead of for a fixed frame count is what
    // lets the page send the frames around the peak of the motion rather than a window that
    // may have missed it. The cap is only a backstop for a performer who never returns.
    // The same tolerance the verifier uses: a fraction of how far the motion actually went,
    // with half the requirement as the floor underneath, so an overshoot that comes back most
    // of the way closes the window and passes together.
    const RETURN_BACK_FRACTION = 0.40;
    const MAX_WINDOW_FRAMES = 30;
    // Past this many frames without reaching the requirement, the attempt is over whether or
    // not the performer thinks so; the server gets the frames and says why they failed.
    const MIN_ATTEMPT_FRAMES = 14;
    // As in deepface/modules/motion.py: a mouth that is already open is a photo, and one that is
    // still open when the window ends did not perform the action, it was already doing it.
    const MOUTH_SHUT = 0.3;
    const MOUTH_RETURN_FRACTION = 0.5;

    let loading = null;

    function clamp(value, low, high) {
        return Math.min(Math.max(value, low), high);
    }

    function degrees(radians) {
        return (radians * 180) / Math.PI;
    }

    function median(values) {
        if (!values.length) return 0;
        const sorted = values.slice().sort((a, b) => a - b);
        const middle = Math.floor(sorted.length / 2);
        return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
    }

    function ratio(numerator, denominator) {
        return denominator <= 1e-6 ? 0 : numerator / denominator;
    }

    // Landmarks are normalized, and a ratio of normalized x to normalized y would be skewed by
    // the frame's aspect ratio, so both sides are scaled into pixels first, as pose.py does.
    function pixelSpan(points, first, second, axis, size) {
        return Math.abs(points[first][axis] - points[second][axis]) * size;
    }

    // R = Ry(yaw) @ Rx(pitch) @ Rz(roll), the split deepface/modules/pose.py uses.
    //
    // The two runtimes hand the same face a transposed matrix: mediapipe's python binding and
    // the browser bundle agree on every landmark but disagree on which way the rotation runs,
    // measured on the same image. Reading it the python way round is what makes the live angles
    // the angles the server will judge; read the other way every sign comes out inverted and the
    // page would steer a performer away from the motion it is asking for.
    //
    // The negations on pitch and yaw mirror pose.py exactly: mediapipe's fitted matrix turns in
    // the opposite sense on those two axes to the textbook y-down decomposition, so both sides
    // negate them to land on positive yaw = the subject's own right and positive pitch = chin
    // up, the convention the challenge signs and the prompts are written against. Measured on a
    // live webcam: without the negations, following the prompts failed every signed action.
    //
    // tasks-vision returns { rows, columns, data } rather than rows of numbers.
    function eulerFromRotation(matrix) {
        const values = matrix.data || matrix;
        const stride = matrix.columns || 4;
        const at = (row, col) => values[col * stride + row];
        const pitch = Math.asin(clamp(at(1, 2), -1, 1));
        if (Math.abs(Math.cos(pitch)) < 1e-6) {
            return { yaw: 0, pitch: degrees(pitch), roll: degrees(Math.atan2(-at(0, 1), at(0, 0))) };
        }
        return {
            yaw: degrees(Math.atan2(-at(0, 2), at(2, 2))),
            pitch: degrees(pitch),
            roll: degrees(Math.atan2(at(1, 0), at(1, 1))),
        };
    }

    function openness(score, normalizedRatio, closed, opened) {
        if (typeof score === "number" && !Number.isNaN(score)) return clamp(score, 0, 1);
        if (opened <= closed) return 0;
        return clamp((normalizedRatio - closed) / (opened - closed), 0, 1);
    }

    function blendshapeScores(result) {
        const scores = {};
        const face = result.faceBlendshapes && result.faceBlendshapes[0];
        if (face && face.categories) {
            for (const category of face.categories) scores[category.categoryName] = category.score;
        }
        return scores;
    }

    function eyeOpenness(points, blink, group, width, height) {
        const normalized = ratio(
            pixelSpan(points, group.top, group.bottom, "y", height),
            pixelSpan(points, group.outer, group.inner, "x", width)
        );
        return openness(
            typeof blink === "number" ? 1 - blink : undefined,
            normalized,
            EYE_CLOSED,
            EYE_OPEN
        );
    }

    // One frame reduced to the same FacePose fields the server measures, or null when the
    // landmarker found no face or reported no pose matrix.
    function measure(result, video) {
        const matrix = result.facialTransformationMatrixes
            ? result.facialTransformationMatrixes[0]
            : null;
        if (!matrix) return null;

        const angles = eulerFromRotation(matrix);
        const points = result.faceLandmarks[0];
        const scores = blendshapeScores(result);
        const width = video.videoWidth;
        const height = video.videoHeight;

        const jaw = openness(
            scores.jawOpen,
            ratio(
                pixelSpan(points, UPPER_LIP, LOWER_LIP, "y", height),
                pixelSpan(points, MOUTH_A_CORNER, MOUTH_B_CORNER, "x", width)
            ),
            JAW_CLOSED,
            JAW_OPEN
        );
        const eyeA = eyeOpenness(points, scores.eyeBlinkLeft, EYE_A, width, height);
        const eyeB = eyeOpenness(points, scores.eyeBlinkRight, EYE_B, width, height);

        return {
            yaw: angles.yaw,
            pitch: angles.pitch,
            roll: angles.roll,
            jaw_open: jaw,
            eye_open: (eyeA + eyeB) / 2,
            eye_a_open: eyeA,
            eye_b_open: eyeB,
        };
    }

    async function createLandmarker(vision, fileset) {
        let lastError = null;
        for (const modelAssetPath of MODEL_URLS) {
            // GPU is faster and usually works; CPU is the fallback for drivers that refuse it
            for (const delegate of ["GPU", "CPU"]) {
                try {
                    return await vision.FaceLandmarker.createFromOptions(fileset, {
                        baseOptions: { modelAssetPath: modelAssetPath, delegate: delegate },
                        runningMode: "VIDEO",
                        numFaces: 1,
                        outputFaceBlendshapes: true,
                        outputFacialTransformationMatrixes: true,
                        minFaceDetectionConfidence: 0.5,
                        minTrackingConfidence: 0.5,
                    });
                } catch (err) {
                    lastError = err;
                }
            }
        }
        throw lastError || new Error("The face landmarker could not be built.");
    }

    // Build the landmarker once and share it, so switching modes or retrying does not pay for
    // the download and the wasm start up again.
    function load() {
        if (loading) return loading;
        loading = (async () => {
            let lastError = null;
            for (const root of RUNTIME_ROOTS) {
                try {
                    const vision = await import(`${root}/vision_bundle.mjs`);
                    const fileset = await vision.FilesetResolver.forVisionTasks(`${root}/wasm`);
                    return await createLandmarker(vision, fileset);
                } catch (err) {
                    lastError = err;
                }
            }
            throw lastError || new Error("The mediapipe runtime could not be loaded.");
        })().catch((err) => {
            // a failed load must not be cached, so a later attempt can try the mirrors again
            loading = null;
            throw err;
        });
        return loading;
    }

    async function createTracker() {
        const landmarker = await load();
        let lastTimestamp = 0;

        return {
            detect(video) {
                if (!video || video.videoWidth === 0) return null;
                // detectForVideo wants strictly increasing timestamps
                const now = Math.max(lastTimestamp + 1, Math.round(performance.now()));
                lastTimestamp = now;
                let result;
                try {
                    result = landmarker.detectForVideo(video, now);
                } catch (err) {
                    return null;
                }
                if (!result || !result.faceLandmarks || !result.faceLandmarks.length) return null;
                return measure(result, video);
            },
            close() {
                try {
                    landmarker.close();
                } catch (err) {
                    // already closed, or the page is going away; nothing to recover from
                }
            },
        };
    }

    // Which FacePose field an action is measured on, as in deepface/modules/motion.py
    const ACTION_FIELDS = { turn: "yaw", nod: "pitch", open_mouth: "jaw_open", blink: "eye_open" };
    const SIGNED_ACTIONS = { turn: true, nod: true };

    /**
     * Watch one action's poses and report how far the performer has got with it.
     *
     * The server takes a baseline from the first frames of the window and counts a hold in
     * consecutive frames past the requirement; both are approximated here over whatever has
     * arrived so far, which is enough to steer a performer and close enough to the verdict not
     * to contradict it. The verdict itself is the server's.
     */
    function createActionMonitor(item, minHoldFrames) {
        const poses = [];
        const field = ACTION_FIELDS[item.action] || "yaw";
        const magnitude = Number(item.magnitude) || 0;
        const holdNeeded =
            item.action === "blink" ? Math.max(MIN_BLINK_HOLD, minHoldFrames) : minHoldFrames;
        const measured = item.action !== "blink";

        const history = [];
        const rolls = [];
        let peak = 0;
        let hold = 0;
        let run = 0;
        let tilt = 0;

        // A causal three frame median, standing in for the centered one pose.py runs. It reads
        // the same at the edges as the server does at its verdict, which is what the numbers on
        // screen have to agree on.
        function push(pose) {
            poses.push(pose);

            if (!measured) {
                // deliberately unsmoothed: a blink is one to a few frames long, and the more open
                // eye decides, so a wink does not read as a blink
                const shut = Math.max(pose.eye_a_open, pose.eye_b_open);
                run = shut <= magnitude ? run + 1 : 0;
                hold = Math.max(hold, run);
                peak = Math.max(peak, 1 - shut);
                return;
            }

            history.push(median(poses.slice(-3).map((entry) => entry[field])));
            rolls.push(median(poses.slice(-3).map((entry) => entry.roll)));

            const value = measuredValue();
            run = value >= magnitude ? run + 1 : 0;
            hold = Math.max(hold, run);
            peak = Math.max(peak, value);

            if (item.action === "nod") {
                tilt = Math.max(tilt, Math.abs(rolls[rolls.length - 1] - rolls[0]));
            }
        }

        function measuredValue() {
            const latest = history[history.length - 1];
            if (item.action === "open_mouth") return latest;
            return (Number(item.sign) || 0) * (latest - median(history.slice(0, 3)));
        }

        // How far back the head still has to come before the window closes, mirroring the
        // verifier's rule so the page never closes a window the server then rejects.
        function returnTolerance() {
            return Math.max(0.5 * magnitude, RETURN_BACK_FRACTION * peak);
        }

        function state() {
            if (!poses.length) {
                return { label: "等待人脸…", fraction: 0, held: false, peak: 0, note: "" };
            }

            const held = hold >= holdNeeded;

            if (!measured) {
                const last = poses[poses.length - 1];
                const opennessNow = Math.max(last.eye_a_open, last.eye_b_open);
                // "shut" is measured against how open this person's eyes are, not against a fixed
                // zero, because eye openness has no fixed zero across cameras and faces. The level
                // is the wider of the opening median and the most open frame seen so far: the
                // server takes the median of the last three as well, which a live hint cannot know,
                // but by the end of the window the running max is the same number.
                const levels = poses.map((entry) => entry.eye_open);
                const level = Math.max(median(levels.slice(0, 3)), Math.max.apply(null, levels));
                const dim = levels.filter((value) => value < level - BLINK_DIM_MARGIN).length;
                // a blink that occupies too much of the window is a held eye, not a blink, and
                // the server rejects it, so the hint has to say so rather than call it done
                const tooLong =
                    dim >= BLINK_HELD_SHUT_FRAMES && dim / levels.length > BLINK_MAX_FRACTION;
                const done = held && !tooLong;
                return {
                    label: done
                        ? "眨眼完成"
                        : "张开 " +
                          Math.round(opennessNow * 100) +
                          "% / 需要 ≤ " +
                          Math.round(magnitude * 100) +
                          "%",
                    fraction: done ? 1 : clamp((magnitude - opennessNow) / magnitude, 0, 1),
                    held: done,
                    peak: peak,
                    note: tooLong ? "闭太久了，眨一下就好" : "",
                };
            }

            const value = measuredValue();
            if (item.action === "open_mouth") {
                const start = history.length ? median(history.slice(0, 3)) : value;
                // A mouth that was already open never performed the action: that is the photo case
                // the server rejects, and no target from here can satisfy it, so say so plainly.
                if (start > MOUTH_SHUT) {
                    return {
                        label: "起点是张开的嘴",
                        fraction: 0,
                        held: false,
                        peak: peak,
                        note: "先闭上嘴，再张大",
                    };
                }
                // Going up is half the action. The window is a fixed number of frames, so the
                // hint has to say when the mouth is back down rather than let the performer stop
                // at the peak and be told at the end that it was still open.
                const backBy = start + MOUTH_RETURN_FRACTION * Math.max(0, peak - start);
                const opened = peak >= magnitude;
                const done = held && value <= backBy;
                return {
                    label: !opened
                        ? "张开 " +
                          Math.round(value * 100) +
                          "% / 需要 " +
                          Math.round(magnitude * 100) +
                          "%"
                        : done
                          ? "张嘴完成"
                          : "合上 " +
                            Math.round(value * 100) +
                            "% / 需要 ≤ " +
                            Math.round(backBy * 100) +
                            "%",
                    fraction: clamp(value / magnitude, 0, 1),
                    held: done,
                    peak: peak,
                    note: opened && !done ? "张大以后合上" : "",
                };
            }

            // Once the requirement is met the instruction has to flip: staying at the peak is
            // what the server rejects, so telling the performer to hold on is telling them to
            // fail. The hint asks for the return instead, and only goes quiet once it happened.
            const back = Math.abs(value) <= returnTolerance();
            const note =
                tilt > MAX_ROLL_DRIFT
                    ? "头保持正，别歪"
                    : value < 0
                      ? "方向反了"
                      : held
                        ? back
                          ? ""
                          : "停一下，再回正"
                        : "";
            return {
                label:
                    (item.action === "turn" ? "偏转 " : "俯仰 ") +
                    value.toFixed(1) +
                    "° / " +
                    magnitude +
                    "°",
                fraction: clamp(value / magnitude, 0, 1),
                held: held,
                peak: peak,
                note: note,
            };
        }

        // The action is over once it has gone past the requirement, been held there and come
        // back toward the pose it started from - the same three things the server looks for.
        // Stopping the capture on that, instead of on a frame count, is what lets the page send
        // the frames around the peak of the motion: a fixed window can end in the middle of a
        // slow motion or start after a quick one, and both read as a failed action for no
        // reason the performer can act on.
        function complete() {
            // too few frames to judge either way is not a reason to stop; the cap is
            if (poses.length < 4) return false;
            if (poses.length >= MAX_WINDOW_FRAMES) return true;
            const needed =
                item.action === "blink" ? Math.max(MIN_BLINK_HOLD, holdNeeded) : holdNeeded;
            // an attempt that never gets past the requirement is not going to get there later
            // either, so stop rather than let the cap run out on a performer who is not moving
            if (hold < needed) return poses.length < MIN_ATTEMPT_FRAMES ? false : true;
            if (item.action === "blink") {
                const levels = poses.map((entry) => entry.eye_open);
                const level = Math.max(median(levels.slice(0, 3)), Math.max.apply(null, levels));
                const dim = levels.filter((value) => value < level - BLINK_DIM_MARGIN).length;
                const tooLong =
                    dim >= BLINK_HELD_SHUT_FRAMES && dim / levels.length > BLINK_MAX_FRACTION;
                // the window has to end with the eyes open again, measured against how open they
                // get in this window: an absolute cutoff would never close for a face whose eyes
                // normally read low, and the window would run to the cap on a correct blink
                const openLevel = Math.max.apply(null, levels);
                return (
                    peak >= 1 - magnitude &&
                    !tooLong &&
                    median(levels.slice(-3)) >= openLevel - BLINK_DIM_MARGIN
                );
            }
            if (item.action === "open_mouth") {
                const start = history.length ? median(history.slice(0, 3)) : 0;
                // a window that opened on an open mouth is rejected for its start state whatever
                // the performer does next, so stop it early and let the page recapture from rest
                if (start > MOUTH_SHUT) return true;
                return measuredValue() <= start + MOUTH_RETURN_FRACTION * Math.max(0, peak - start);
            }
            // a turn or a nod is over when its tail is inside the verifier's tolerance, taken as
            // the median of the last three - the same window the verifier ends its baseline on
            const baseline = median(history.slice(0, 3));
            return Math.abs(median(history.slice(-3)) - baseline) <= returnTolerance();
        }

        return { push: push, state: state, complete: complete };
    }

    // How many times one action may be redone on the spot. A pre-recorded or printed spoof fails
    // every attempt identically, because the verdict over a given series of frames is
    // deterministic, so retrying proves liveness rather than weakening it; the cap bounds the
    // worst case and leaves each verdict to the server.
    const MAX_ACTION_RETRIES = 2;

    function shouldRetryAction(report, attempt) {
        return Boolean(report) && !report.passed && attempt < MAX_ACTION_RETRIES;
    }

    // A redo replaces the action's frames instead of extending them: the server judges a window
    // from its first frames, so keeping a failed window in the group would keep its start state.
    function replaceActionFrames(frames, actionIndex) {
        return frames.filter((entry) => entry.action !== actionIndex);
    }

    global.LivenessVision = {
        load: load,
        createTracker: createTracker,
        MAX_WINDOW_FRAMES: MAX_WINDOW_FRAMES,
        MAX_ACTION_RETRIES: MAX_ACTION_RETRIES,
        createActionMonitor: createActionMonitor,
        shouldRetryAction: shouldRetryAction,
        replaceActionFrames: replaceActionFrames,
        eulerFromRotation: eulerFromRotation,
    };
})(window);