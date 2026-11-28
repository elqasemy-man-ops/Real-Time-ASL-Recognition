from __future__ import annotations

import argparse
import time

import cv2
import numpy as np

from camera import Camera, CameraError
from dynamic_gestures import DynamicGestureDetector
from hand_detector import HandDetector, HandDetectorError
from predictor import UNKNOWN, Predictor, PredictorError
from stabilizer import LandmarkSmoother, LetterValidator, PredictionStabilizer


WINDOW_TITLE = "ASL Sign Language Recognition"
QUIT_KEY = ord("q")
SPACE_KEY = 32
BACKSPACE_KEY = 8
CLEAR_KEY = ord("c")
DEFAULT_CONFIDENCE_THRESHOLD = 0.5
DEFAULT_MARGIN_THRESHOLD = 0.05
DEFAULT_STABLE_FRAMES = 20
DEFAULT_COOLDOWN_FRAMES = 15
HISTORY_SIZE = 12
SMOOTHING_ALPHA = 0.45


def put_right(
    frame: np.ndarray,
    text: str,
    y: int,
    font: int,
    scale: float,
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    size, _ = cv2.getTextSize(text, font, scale, thickness)
    cv2.putText(
        frame,
        text,
        (frame.shape[1] - size[0] - 14, y),
        font,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def put_centered(
    frame: np.ndarray,
    text: str,
    y: int,
    scale: float,
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x = max(0, (frame.shape[1] - size[0]) // 2)
    cv2.putText(
        frame,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def draw_hud(
    frame: np.ndarray,
    letter: str,
    confidence: float | None,
    margin: float | None,
    fps: float,
    detected: bool,
    history: list[str],
    sentence: str,
    progress: float,
    cooldown: int,
    backend: str,
    dynamic: bool,
) -> None:
    height, width = frame.shape[:2]

    cv2.rectangle(frame, (0, 0), (width, 74), (22, 22, 26), -1)
    cv2.putText(
        frame,
        WINDOW_TITLE,
        (14, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    put_centered(frame, f"MediaPipe: {backend}", 28, 0.6, (180, 190, 210), 1)
    put_right(frame, f"FPS: {fps:.0f}", 28, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

    status = "HAND: DETECTED" if detected else "NO HAND DETECTED"
    status_color = (80, 220, 120) if detected else (90, 130, 255)
    cv2.putText(
        frame,
        status,
        (14, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        status_color,
        1,
        cv2.LINE_AA,
    )

    if detected:
        if dynamic:
            letter_color = (80, 200, 255)
        elif letter == UNKNOWN:
            letter_color = (90, 180, 255)
        else:
            letter_color = (60, 255, 180)
        put_centered(frame, "·" if letter == UNKNOWN else letter, height // 2 + 20, 4.0, letter_color, 8)

        confidence_text = "n/a" if confidence is None else f"{confidence * 100:.0f}%"
        margin_text = "n/a" if margin is None else f"{margin:.2f}"
        put_centered(
            frame,
            f"confidence {confidence_text}   margin {margin_text}",
            height // 2 + 62,
            0.8,
            (255, 255, 255),
            2,
        )

        bar_width = min(320, width - 40)
        bar_x = (width - bar_width) // 2
        bar_y = height // 2 + 78
        confidence_value = 0.0 if confidence is None else max(0.0, min(1.0, confidence))
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + 10), (60, 60, 70), -1)
        cv2.rectangle(
            frame, (bar_x, bar_y), (bar_x + int(bar_width * confidence_value), bar_y + 10),
            letter_color, -1
        )

        progress_y = bar_y + 18
        cv2.rectangle(frame, (bar_x, progress_y), (bar_x + bar_width, progress_y + 10), (60, 60, 70), -1)
        cv2.rectangle(
            frame,
            (bar_x, progress_y),
            (bar_x + int(bar_width * max(0.0, min(1.0, progress))), progress_y + 10),
            (255, 200, 80),
            -1,
        )
        state = f"COOLDOWN {cooldown}" if cooldown > 0 else f"STABLE {int(progress * 100)}%"
        put_centered(frame, state, progress_y + 30, 0.65, (255, 200, 80), 2)
        if dynamic:
            put_centered(frame, "DYNAMIC", progress_y + 58, 0.8, (80, 200, 255), 2)
    else:
        put_centered(frame, "Show your hand to the camera", height // 2, 0.9, (120, 160, 255), 2)
        put_centered(frame, UNKNOWN, height // 2 + 50, 2.4, (90, 180, 255), 4)

    panel_top = height - 92
    cv2.rectangle(frame, (0, panel_top), (width, height), (22, 22, 26), -1)
    cv2.putText(
        frame,
        f"Sentence: {sentence if sentence else '-'}",
        (14, height - 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    history_text = " ".join(history[-HISTORY_SIZE:]) if history else "-"
    cv2.putText(
        frame,
        f"History: {history_text}",
        (14, height - 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (210, 210, 210),
        1,
        cv2.LINE_AA,
    )
    put_right(
        frame,
        "SPACE space | BKSP del | C clear | Q quit",
        height - 28,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reconnaissance ASL A-Z avec webcam")
    parser.add_argument("--camera", type=int, default=0, help="index de la webcam")
    parser.add_argument("--duration", type=float, default=None, help="arret automatique (secondes)")
    parser.add_argument(
        "--confidence", type=float, default=DEFAULT_CONFIDENCE_THRESHOLD, help="seuil de confiance"
    )
    parser.add_argument(
        "--margin", type=float, default=DEFAULT_MARGIN_THRESHOLD, help="ecart minimal top1/top2"
    )
    parser.add_argument(
        "--stable-frames", type=int, default=DEFAULT_STABLE_FRAMES, help="frames avant validation"
    )
    parser.add_argument(
        "--cooldown", type=int, default=DEFAULT_COOLDOWN_FRAMES, help="frames apres validation"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        predictor = Predictor()
        detector = HandDetector()
    except (PredictorError, HandDetectorError) as exc:
        print(f"Erreur d'initialisation: {exc}")
        return 1

    try:
        camera = Camera(index=args.camera)
        camera.open()
    except CameraError as exc:
        detector.close()
        print(f"Erreur webcam: {exc}")
        return 1

    smoother = LandmarkSmoother(alpha=SMOOTHING_ALPHA)
    stabilizer = PredictionStabilizer()
    validator = LetterValidator(args.stable_frames, args.cooldown)
    dynamic = DynamicGestureDetector()
    history: list[str] = []
    sentence = ""

    print(f"Modele charge: {predictor.path.name}")
    print(
        f"{len(predictor.class_letters)} classes A-Z, {predictor.feature_count} features (x,y)."
    )
    print(f"MediaPipe backend: {detector.backend}")
    print(
        f"Seuils: confiance >= {args.confidence:.2f}, marge >= {args.margin:.2f}, "
        f"validation={args.stable_frames} frames, cooldown={args.cooldown} frames."
    )

    started = time.perf_counter()
    previous = started
    fps = 0.0

    try:
        while True:
            if args.duration is not None and time.perf_counter() - started >= args.duration:
                break

            try:
                frame = camera.read()
            except CameraError as exc:
                print(f"Erreur webcam: {exc}")
                break

            now = time.perf_counter()
            elapsed = now - previous
            previous = now
            if elapsed > 0:
                instant_fps = 1.0 / elapsed
                fps = instant_fps if fps == 0.0 else fps * 0.9 + instant_fps * 0.1

            detections = detector.detect(frame)
            letter = UNKNOWN
            confidence: float | None = None
            margin: float | None = None
            progress = 0.0
            cooldown = validator.cooldown
            dynamic_flag = False
            validated: str | None = None

            if detections:
                detection = detections[0]
                smoothed = smoother.apply(detection.landmarks)
                try:
                    prediction = predictor.predict_details(
                        smoothed, frame.shape[1], frame.shape[0]
                    )
                except PredictorError as exc:
                    print(f"Prediction ignoree: {exc}")
                    prediction = None

                if prediction is not None:
                    confident = predictor.is_confident(
                        prediction.confidence, prediction.margin, args.confidence, args.margin
                    )
                    hint = prediction.letter if confident else None
                    gesture = dynamic.update(smoothed, now, hint)

                    if gesture is not None:
                        letter = gesture.letter
                        confidence = gesture.score
                        margin = None
                        dynamic_flag = True
                        stabilizer.force(letter)
                        validator.accept(letter)
                        validated = letter
                    else:
                        candidate = prediction.letter if confident else UNKNOWN
                        letter = stabilizer.update(candidate)
                        confidence = prediction.confidence
                        margin = prediction.margin
                        letter, progress, validated, cooldown = validator.update(letter, confident)
                else:
                    stabilizer.update(UNKNOWN)
                    dynamic.reset()
                    letter, progress, validated, cooldown = validator.update(UNKNOWN, False)

                detector.draw(frame, detection)
                x1, y1, x2, y2 = detection.bbox
                cv2.rectangle(frame, (x1, y1), (x2, y2), (60, 255, 180), 3)
            else:
                smoother.reset()
                dynamic.reset()
                stabilizer.update(UNKNOWN)
                letter, progress, validated, cooldown = validator.update(UNKNOWN, False)

            if validated is not None:
                sentence += validated
                history.append(validated)

            draw_hud(
                frame,
                letter,
                confidence,
                margin,
                fps,
                bool(detections),
                history,
                sentence,
                progress,
                cooldown,
                detector.backend or "inconnu",
                dynamic_flag,
            )
            cv2.imshow(WINDOW_TITLE, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == QUIT_KEY:
                break
            if key == SPACE_KEY:
                sentence += " "
            elif key == BACKSPACE_KEY:
                sentence = sentence[:-1]
            elif key == CLEAR_KEY:
                sentence = ""
    finally:
        camera.release()
        detector.close()
        cv2.destroyAllWindows()

    print(f"Phrase finale: {sentence if sentence else '-'}")
    print(f"Historique final: {' '.join(history) if history else '-'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
