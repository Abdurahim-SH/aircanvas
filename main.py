import time
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np


PINCH_THRESHOLD_RATIO = 0.35

PINCH_RELEASE_FACTOR = 1.18


SAMPLE_HZ = 60.0


SMOOTH_ALPHA = 0.35


COLORS_BGR = {
    1: (0, 0, 255),
    2: (0, 255, 0),
    3: (255, 0, 0),
}


BRUSH_THICKNESS = 6
ERASE_THICKNESS = 8


@dataclass
class StrokePoint:
    x: int
    y: int
    color_id: int


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def _hand_scale_px(lm, w: int, h: int) -> float:
    p1 = np.array([lm.landmark[5].x * w, lm.landmark[5].y * h],
                  dtype=np.float32)
    p2 = np.array([lm.landmark[17].x *
                   w, lm.landmark[17].y *
                   h], dtype=np.float32)
    d = _dist(p1, p2)
    return max(1.0, d)


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (index 0).")

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("Failed to read from webcam.")

    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]

    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    strokes: list[list[StrokePoint]] = []
    active_stroke = None

    current_color_id = 1
    pinching = False
    pinch_closed_distance = None

    filtered_tip = None
    last_sample_time = 0.0

    last_draw_pt = None

    cv2.namedWindow("Pinch Stylus", cv2.WINDOW_NORMAL)

    def reset_stylus_state():
        nonlocal pinching, pinch_closed_distance, active_stroke, last_sample_time
        nonlocal filtered_tip, last_draw_pt
        pinching = False
        pinch_closed_distance = None
        active_stroke = None
        last_sample_time = 0.0
        filtered_tip = None
        last_draw_pt = None

    reset_stylus_state()

    while True:
        ok, frame = cap.read()
        if not ok:
            continue

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = hands.process(rgb)
        rgb.flags.writeable = True

        draw_frame = frame.copy()

        color_bgr = COLORS_BGR.get(current_color_id, (0, 0, 255))
        cv2.putText(
            draw_frame,
            f"Color: {current_color_id}  (keys 1/2/3) | Quit: q | Clear: c",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (220, 220, 220),
            2,
            cv2.LINE_AA,
        )

        if results.multi_hand_landmarks:
            lm = results.multi_hand_landmarks[0]

            hand_scale = _hand_scale_px(lm, w, h)

            thumb_tip = np.array(
                [lm.landmark[4].x * w, lm.landmark[4].y * h], dtype=np.float32
            )
            index_tip = np.array(
                [lm.landmark[8].x * w, lm.landmark[8].y * h], dtype=np.float32
            )

            d = _dist(thumb_tip, index_tip)
            pinch_threshold = PINCH_THRESHOLD_RATIO * hand_scale
            pinch_release_threshold = pinch_threshold * PINCH_RELEASE_FACTOR

            is_pinch_now = pinching
            if not pinching and d < pinch_threshold:
                is_pinch_now = True
            elif pinching and d > pinch_release_threshold:
                is_pinch_now = False

            if is_pinch_now and not pinching:
                active_stroke = []
                strokes.append(active_stroke)
                filtered_tip = None
                last_draw_pt = None

                last_sample_time = 0.0
                pinching = True

            elif not is_pinch_now and pinching:
                pinching = False
                active_stroke = None
                last_draw_pt = None

            if pinching:
                tip = index_tip
                if filtered_tip is None:
                    filtered_tip = tip.copy()
                else:
                    filtered_tip = SMOOTH_ALPHA * tip + \
                        (1.0 - SMOOTH_ALPHA) * filtered_tip

                x = int(_clamp(filtered_tip[0], 0, w - 1))
                y = int(_clamp(filtered_tip[1], 0, h - 1))

                now = time.perf_counter()
                min_dt = 1.0 / max(1e-3, SAMPLE_HZ)
                if now - last_sample_time >= min_dt:
                    last_sample_time = now

                    pt = StrokePoint(x=x, y=y, color_id=current_color_id)
                    if active_stroke is not None:
                        active_stroke.append(pt)

                    if last_draw_pt is not None:
                        cv2.line(canvas, last_draw_pt, (x, y),
                                 color_bgr, BRUSH_THICKNESS)
                    last_draw_pt = (x, y)
                cv2.circle(draw_frame, (x, y), 6, color_bgr, -1)

            mp_draw.draw_landmarks(draw_frame, lm, mp_hands.HAND_CONNECTIONS)

        else:
            cv2.putText(
                draw_frame,
                "No hand detected. Face a window/lamp for better lighting.",
                (10, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

        out = cv2.addWeighted(draw_frame, 0.85, canvas, 0.55, 0.0)

        cv2.imshow("Pinch Stylus", out)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        if key == ord("c"):
            canvas[:] = 0
            strokes.clear()
            reset_stylus_state()
        if key in (ord("1"), ord("2"), ord("3")):
            cid = int(chr(key))
            if cid in COLORS_BGR:
                current_color_id = cid

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
