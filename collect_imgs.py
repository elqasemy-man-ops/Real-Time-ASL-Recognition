from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2

from camera import Camera, CameraError


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
WINDOW_TITLE = "ASL Data Collection"
LETTERS = tuple(chr(ord("A") + index) for index in range(26))
SESSION_PATTERN = re.compile(r"^s\d+$")
INSTRUCTION = "bouge legerement la main (distance, angle)"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collecte d'images ASL par session")
    parser.add_argument("--letters", nargs="+", default=list(LETTERS), help="lettres a recollecter")
    parser.add_argument("--session", default="s1", help="nom de session (ex: s1, s2)")
    parser.add_argument("--count", type=int, default=200, help="images par lettre")
    parser.add_argument("--camera", type=int, default=0, help="index de la webcam")
    return parser.parse_args(argv)


def validate_letters(letters: list[str]) -> list[str]:
    cleaned: list[str] = []
    for value in letters:
        letter = value.strip().upper()
        if len(letter) != 1 or letter not in LETTERS:
            raise ValueError(f"Lettre invalide: {value}")
        if letter not in cleaned:
            cleaned.append(letter)
    return cleaned


def next_start_index(class_dir: Path, session: str) -> int:
    prefix = f"{session}_"
    indices = []
    for path in class_dir.glob(f"{prefix}*.jpg"):
        suffix = path.name[len(prefix) : -4]
        if suffix.isdigit():
            indices.append(int(suffix))
    return max(indices) + 1 if indices else 0


def wait_for_user(camera: Camera, letter: str, session: str) -> None:
    while True:
        frame = camera.read()
        cv2.putText(
            frame,
            f"{session} - Letter {letter} - Ready? Press Q",
            (40, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            INSTRUCTION,
            (40, 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 200, 80),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow(WINDOW_TITLE, frame)
        if cv2.waitKey(25) & 0xFF == ord("q"):
            return


def capture_class(camera: Camera, class_dir: Path, letter: str, session: str, count: int) -> None:
    start = next_start_index(class_dir, session)
    for offset in range(count):
        frame = camera.read()
        display = frame.copy()
        cv2.putText(
            display,
            f"{letter} / {session} - {INSTRUCTION}",
            (20, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 200, 80),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            display,
            f"{offset + 1}/{count}",
            (20, display.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow(WINDOW_TITLE, display)
        cv2.imwrite(str(class_dir / f"{session}_{start + offset}.jpg"), frame)
        cv2.waitKey(25)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not SESSION_PATTERN.match(args.session):
        print("Session invalide: utilisez un nom comme s1 ou s2.")
        return 1
    if args.count <= 0:
        print("--count doit etre superieur a 0.")
        return 1
    try:
        letters = validate_letters(args.letters)
    except ValueError as exc:
        print(exc)
        return 1

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    try:
        with Camera(index=args.camera) as camera:
            for letter in letters:
                class_index = ord(letter) - ord("A")
                class_dir = DATA_DIR / str(class_index)
                class_dir.mkdir(exist_ok=True)
                start = next_start_index(class_dir, args.session)
                print(
                    f"Collecting {letter} (class {class_index}) - "
                    f"{args.count} images, session {args.session}, from {start}"
                )
                wait_for_user(camera, letter, args.session)
                capture_class(camera, class_dir, letter, args.session, args.count)
    except CameraError as exc:
        print(f"Erreur webcam: {exc}")
        return 1
    finally:
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
