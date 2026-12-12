from __future__ import annotations

import argparse
import shutil
import tempfile
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
ADMIN_DIR = BASE_DIR / "admin"

ADMIN_PASSWORD = "1234"
PHOTO_COUNT = 20
STABLE_FRAMES = 5
LBPH_DISTANCE_THRESHOLD = 60.0
MIN_ACCEPTANCE_ACCURACY = 0.75
MIN_EVALUATION_SAMPLES_PER_CLASS = 20
PHOTO_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
Capture = Callable[[Path], list[Path]]
OpenPage = Callable[[str], None]

DASHBOARD_URL = (
    "https://theeyad.github.io/Al-Adl-Orgainization/"
    "dashboard_page/dashboard.html"
)
HOME_URL = "https://theeyad.github.io/Al-Adl-Orgainization/home_page/home.html"


class CaptureCancelled(Exception):
    pass


@dataclass(frozen=True)
class EvaluationResult:
    condition: str
    accuracy: float
    error_rate: float
    false_accept_rate: float
    false_reject_rate: float
    correct_admin: int
    false_rejects: int
    correct_rejects: int
    false_accepts: int
    admin_samples: int
    impostor_samples: int
    no_face_samples: int
    passed: bool


def ask_yes_no(prompt: str) -> bool:
    while True:
        answer = input(prompt).strip().lower()
        if answer in {"y", "yes"}:
            return True
        if answer in {"n", "no"}:
            return False
        print("Please enter y or n.")


def capture_photos(destination: Path) -> list[Path]:
    destination.mkdir(parents=True, exist_ok=True)
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError("Could not open the camera.")

    photos: list[Path] = []
    window_name = "Face verification - Space: capture, Esc: cancel"
    try:
        while len(photos) < PHOTO_COUNT:
            success, frame = camera.read()
            if not success:
                raise RuntimeError("Could not read a frame from the camera.")

            preview = frame.copy()
            cv2.putText(
                preview,
                f"Photos remaining: {PHOTO_COUNT - len(photos)}",
                (15, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(window_name, preview)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                raise CaptureCancelled("Photo capture was cancelled.")
            if key == ord(" "):
                photo_path = destination / f"photo_{len(photos) + 1:02d}.jpg"
                if not cv2.imwrite(str(photo_path), frame):
                    raise RuntimeError(f"Could not save captured photo: {photo_path}")
                photos.append(photo_path)
                print(f"\rCaptured {len(photos)}/{PHOTO_COUNT} photos", end="")

        print()
        return photos
    finally:
        camera.release()
        cv2.destroyAllWindows()


def _face_detector() -> cv2.CascadeClassifier:
    cascade_path = (
        Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    )
    detector = cv2.CascadeClassifier(str(cascade_path))
    if detector.empty():
        raise RuntimeError(f"Could not load the face detector: {cascade_path}")
    return detector


def _largest_face(image: np.ndarray, detector: cv2.CascadeClassifier) -> np.ndarray | None:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(80, 80),
    )
    if len(faces) == 0:
        return None

    x, y, width, height = max(faces, key=lambda face: face[2] * face[3])
    face = gray[y : y + height, x : x + width]
    return cv2.resize(face, (200, 200))


def _load_admin_recognizer(
    admin_dir: Path,
    detector: cv2.CascadeClassifier,
) -> cv2.face_LBPHFaceRecognizer | None:
    admin_faces: list[np.ndarray] = []
    for image_path in admin_dir.rglob("*"):
        if image_path.suffix.lower() not in PHOTO_EXTENSIONS:
            continue
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Skipping unreadable admin image: {image_path}")
            continue
        face = _largest_face(image, detector)
        if face is not None:
            admin_faces.append(face)

    if not admin_faces:
        print("No usable admin face images were found; treating this as no match.")
        return None

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    labels = np.zeros(len(admin_faces), dtype=np.int32)
    recognizer.train(admin_faces, labels)
    return recognizer


def _is_admin_face(
    face: np.ndarray,
    recognizer: cv2.face_LBPHFaceRecognizer | None,
) -> bool:
    if recognizer is None:
        return False
    label, distance = recognizer.predict(face)
    return label == 0 and distance <= LBPH_DISTANCE_THRESHOLD


def classify_image(
    image_path: Path,
    recognizer: cv2.face_LBPHFaceRecognizer,
    detector: cv2.CascadeClassifier | None = None,
) -> tuple[bool | None, float | None]:
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    face = _largest_face(
        image,
        detector if detector is not None else _face_detector(),
    )
    if face is None:
        return None, None

    label, distance = recognizer.predict(face)
    return label == 0 and distance <= LBPH_DISTANCE_THRESHOLD, float(distance)


def _images_in(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in PHOTO_EXTENSIONS
    )


def _evaluate_condition(
    condition: str,
    admin_images: list[Path],
    impostor_images: list[Path],
    recognizer: cv2.face_LBPHFaceRecognizer,
    detector: cv2.CascadeClassifier,
) -> EvaluationResult:
    if len(admin_images) < MIN_EVALUATION_SAMPLES_PER_CLASS:
        raise ValueError(
            f"{condition}: needs at least {MIN_EVALUATION_SAMPLES_PER_CLASS} "
            f"held-out admin images; found {len(admin_images)}."
        )
    if len(impostor_images) < MIN_EVALUATION_SAMPLES_PER_CLASS:
        raise ValueError(
            f"{condition}: needs at least {MIN_EVALUATION_SAMPLES_PER_CLASS} "
            f"impostor images; found {len(impostor_images)}."
        )

    correct_admin = 0
    false_rejects = 0
    correct_rejects = 0
    false_accepts = 0
    no_face_samples = 0

    for image_path in admin_images:
        verdict, _distance = classify_image(image_path, recognizer, detector)
        if verdict is None:
            no_face_samples += 1
        if verdict is True:
            correct_admin += 1
        else:
            false_rejects += 1

    for image_path in impostor_images:
        verdict, _distance = classify_image(image_path, recognizer, detector)
        if verdict is None:
            no_face_samples += 1
        if verdict is True:
            false_accepts += 1
        else:
            correct_rejects += 1

    admin_count = len(admin_images)
    impostor_count = len(impostor_images)
    total = admin_count + impostor_count
    accuracy = (correct_admin + correct_rejects) / total
    return EvaluationResult(
        condition=condition,
        accuracy=accuracy,
        error_rate=1.0 - accuracy,
        false_accept_rate=false_accepts / impostor_count,
        false_reject_rate=false_rejects / admin_count,
        correct_admin=correct_admin,
        false_rejects=false_rejects,
        correct_rejects=correct_rejects,
        false_accepts=false_accepts,
        admin_samples=admin_count,
        impostor_samples=impostor_count,
        no_face_samples=no_face_samples,
        passed=accuracy > MIN_ACCEPTANCE_ACCURACY,
    )


def evaluate_authentication_dataset(
    evaluation_root: Path,
    admin_dir: Path = ADMIN_DIR,
) -> list[EvaluationResult]:
    if not evaluation_root.is_dir():
        raise ValueError(f"Evaluation folder does not exist: {evaluation_root}")

    training_images = _images_in(admin_dir)
    if not training_images:
        raise ValueError(
            f"No enrollment images found in {admin_dir}. "
            "Enroll the admin before evaluating test images."
        )

    conditions = sorted(path for path in evaluation_root.iterdir() if path.is_dir())
    if not conditions:
        raise ValueError(
            f"No evaluation conditions found under {evaluation_root}. "
            "Expected folders such as clean/admin and clean/impostor."
        )

    detector = _face_detector()
    recognizer = _load_admin_recognizer(admin_dir, detector)
    if recognizer is None:
        raise ValueError(
            f"Could not detect a face in any enrollment image under {admin_dir}."
        )

    results: list[EvaluationResult] = []
    for condition_dir in conditions:
        admin_images = _images_in(condition_dir / "admin")
        impostor_images = _images_in(condition_dir / "impostor")
        if not admin_images and not impostor_images:
            continue
        results.append(
            _evaluate_condition(
                condition_dir.name,
                admin_images,
                impostor_images,
                recognizer,
                detector,
            )
        )

    if not results:
        raise ValueError(
            f"No admin/impostor evaluation images found under {evaluation_root}."
        )
    return results


def print_evaluation_results(results: list[EvaluationResult]) -> None:
    print(
        "Condition       Accuracy  Error    FAR      FRR      "
        "Admin correct/rejected  Impostor rejected/accepted  No face  Result"
    )
    for result in results:
        status = "PASS" if result.passed else "FAIL"
        print(
            f"{result.condition:<15} "
            f"{result.accuracy:>6.1%}   "
            f"{result.error_rate:>6.1%}   "
            f"{result.false_accept_rate:>6.1%}   "
            f"{result.false_reject_rate:>6.1%}   "
            f"{result.correct_admin}/{result.false_rejects}                 "
            f"{result.correct_rejects}/{result.false_accepts}                  "
            f"{result.no_face_samples:<7} {status} "
            f"(>{MIN_ACCEPTANCE_ACCURACY:.0%} accuracy required)"
        )
    print(
        "FAR = false accepts / impostor images; "
        "FRR = false rejects / genuine admin images."
    )


def _update_verdict_streak(
    previous_verdict: bool | None,
    streak: int,
    verdict: bool | None,
) -> tuple[bool | None, int]:
    if verdict is None:
        return None, 0
    if verdict == previous_verdict:
        return verdict, streak + 1
    return verdict, 1


def _move_capture_set(capture_dir: Path, destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    session_name = datetime.now().strftime("session-%Y%m%d-%H%M%S-%f")
    session_dir = destination / session_name
    shutil.move(str(capture_dir), str(session_dir))
    return session_dir


def _open_page(url: str) -> None:
    if not webbrowser.open(url):
        raise RuntimeError(f"Could not open a browser. Please visit: {url}")


def enroll_admin(
    admin_dir: Path,
    capture_root: Path,
    capture: Capture = capture_photos,
) -> Path:
    password = input("Provide password: ")
    if password != ADMIN_PASSWORD:
        raise PermissionError("Incorrect admin password; no photos were saved.")

    admin_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".capture-", dir=capture_root) as temp:
        capture_dir = Path(temp)
        capture(capture_dir)
        return _move_capture_set(capture_dir, admin_dir)


def verify_user(
    admin_dir: Path,
    open_page: OpenPage = _open_page,
    camera_factory: Callable[[int], cv2.VideoCapture] = cv2.VideoCapture,
) -> str:
    admin_dir.mkdir(parents=True, exist_ok=True)
    detector = _face_detector()
    recognizer = _load_admin_recognizer(admin_dir, detector)
    camera = camera_factory(0)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError("Could not open the camera.")

    previous_verdict: bool | None = None
    streak = 0
    window_name = "Face verification - Esc: cancel"
    try:
        while True:
            success, frame = camera.read()
            if not success:
                raise RuntimeError("Could not read a frame from the camera.")

            face = _largest_face(frame, detector)
            verdict = None if face is None else _is_admin_face(face, recognizer)
            previous_verdict, streak = _update_verdict_streak(
                previous_verdict,
                streak,
                verdict,
            )

            if verdict is None:
                status = "No face detected - waiting..."
            elif verdict:
                status = f"Admin match: {streak}/{STABLE_FRAMES}"
            else:
                status = f"Not an admin: {streak}/{STABLE_FRAMES}"

            preview = frame.copy()
            cv2.putText(
                preview,
                status,
                (15, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0) if verdict else (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(window_name, preview)

            if streak >= STABLE_FRAMES:
                result = "authenticated" if verdict else "unauthenticated"
                open_page(DASHBOARD_URL if verdict else HOME_URL)
                return result

            if cv2.waitKey(1) & 0xFF == 27:
                raise CaptureCancelled("Face verification was cancelled.")
    finally:
        camera.release()
        cv2.destroyAllWindows()


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Live face authentication and offline image evaluation."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--image",
        type=Path,
        help="Classify one image as authenticated admin or not authenticated.",
    )
    mode.add_argument(
        "--evaluate",
        type=Path,
        metavar="FOLDER",
        help=(
            "Evaluate clean/noisy test conditions in FOLDER. Each condition "
            "must contain admin/ and impostor/ subfolders."
        ),
    )
    parser.add_argument(
        "--admin-dir",
        type=Path,
        default=ADMIN_DIR,
        help=f"Admin enrollment image folder (default: {ADMIN_DIR}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _argument_parser().parse_args(argv)

    try:
        if args.image is not None:
            detector = _face_detector()
            recognizer = _load_admin_recognizer(args.admin_dir, detector)
            if recognizer is None:
                raise ValueError(
                    f"No usable admin face images found in {args.admin_dir}."
                )
            verdict, distance = classify_image(args.image, recognizer, detector)
            if verdict is None:
                print("No face detected; authentication was not confirmed.")
            else:
                result = "Authenticated admin" if verdict else "Not authenticated"
                print(f"{result} (LBPH distance: {distance:.2f})")
            return 0

        if args.evaluate is not None:
            results = evaluate_authentication_dataset(args.evaluate, args.admin_dir)
            print_evaluation_results(results)
            return 0

        args.admin_dir.mkdir(parents=True, exist_ok=True)
        if ask_yes_no("Add Admin? (y/n): "):
            saved_to = enroll_admin(args.admin_dir, BASE_DIR)
            print(f"Admin photos saved to {saved_to}")
            return 0

        result = verify_user(args.admin_dir)
        print(f"Verification result: {result}")
        return 0
    except (
        CaptureCancelled,
        PermissionError,
        RuntimeError,
        OSError,
        ValueError,
        cv2.error,
    ) as error:
        print(f"Error: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
