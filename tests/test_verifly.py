import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import verifly


class FakeFrame:
    shape = (480, 640, 3)

    def copy(self) -> "FakeFrame":
        return self


class FakeCamera:
    def __init__(self, frames: list[FakeFrame]) -> None:
        self.frames = iter(frames)
        self.released = False

    def isOpened(self) -> bool:
        return True

    def read(self) -> tuple[bool, FakeFrame]:
        return True, next(self.frames)

    def release(self) -> None:
        self.released = True


class LiveVerificationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.admin_dir = self.root / "admin"

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _run_verification(
        self,
        verdicts: list[bool],
        open_page: Mock,
    ) -> tuple[str, FakeCamera, Mock]:
        camera = FakeCamera([FakeFrame() for _ in verdicts])
        face = np.zeros((200, 200), dtype=np.uint8)
        with patch.object(verifly, "_face_detector", return_value=object()), patch.object(
            verifly, "_load_admin_recognizer", return_value=object()
        ), patch.object(
            verifly, "_largest_face", return_value=face
        ), patch.object(
            verifly, "_is_admin_face", side_effect=verdicts
        ), patch.object(
            verifly.cv2, "putText"
        ), patch.object(
            verifly.cv2, "imshow"
        ), patch.object(
            verifly.cv2, "waitKey", return_value=0
        ), patch.object(
            verifly.cv2, "destroyAllWindows"
        ), patch.object(
            verifly.cv2, "imwrite"
        ) as imwrite:
            result = verifly.verify_user(
                self.admin_dir,
                open_page=open_page,
                camera_factory=lambda _index: camera,
            )
        return result, camera, imwrite

    def test_five_consecutive_admin_frames_open_dashboard_without_saving(self) -> None:
        open_page = Mock()
        result, camera, imwrite = self._run_verification([True] * 5, open_page)

        self.assertEqual(result, "matched")
        open_page.assert_called_once_with(verifly.DASHBOARD_URL)
        self.assertTrue(camera.released)
        imwrite.assert_not_called()
        self.assertFalse((self.root / "users").exists())

    def test_five_consecutive_non_admin_frames_open_home_without_saving(self) -> None:
        open_page = Mock()
        result, camera, imwrite = self._run_verification([False] * 5, open_page)

        self.assertEqual(result, "unmatched")
        open_page.assert_called_once_with(verifly.HOME_URL)
        self.assertTrue(camera.released)
        imwrite.assert_not_called()
        self.assertFalse((self.root / "users").exists())

    def test_no_face_waits_until_escape_without_opening_a_page(self) -> None:
        camera = FakeCamera([FakeFrame(), FakeFrame()])
        open_page = Mock()
        with patch.object(verifly, "_face_detector", return_value=object()), patch.object(
            verifly, "_load_admin_recognizer", return_value=None
        ), patch.object(verifly, "_largest_face", return_value=None), patch.object(
            verifly.cv2, "putText"
        ), patch.object(
            verifly.cv2, "imshow"
        ), patch.object(
            verifly.cv2, "waitKey", side_effect=[0, 27]
        ), patch.object(
            verifly.cv2, "destroyAllWindows"
        ):
            with self.assertRaises(verifly.CaptureCancelled):
                verifly.verify_user(
                    self.admin_dir,
                    open_page=open_page,
                    camera_factory=lambda _index: camera,
                )

        open_page.assert_not_called()
        self.assertTrue(camera.released)
        self.assertFalse((self.root / "users").exists())

    def test_no_face_resets_the_consecutive_verdict_streak(self) -> None:
        previous_verdict: bool | None = None
        streak = 0
        for verdict in [True, True, None, True, True, True, True]:
            previous_verdict, streak = verifly._update_verdict_streak(
                previous_verdict,
                streak,
                verdict,
            )

        self.assertEqual(previous_verdict, True)
        self.assertEqual(streak, 4)


class AdminEnrollmentTests(unittest.TestCase):
    def test_enrollment_saves_twenty_captures_under_admin(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            admin_dir = root / "admin"

            def fake_capture(destination: Path) -> list[Path]:
                photos = []
                for index in range(verifly.PHOTO_COUNT):
                    path = destination / f"photo_{index + 1:02d}.jpg"
                    path.write_bytes(b"test")
                    photos.append(path)
                return photos

            with patch("builtins.input", return_value="1234"):
                saved_to = verifly.enroll_admin(admin_dir, root, fake_capture)

            self.assertEqual(len(list(saved_to.glob("photo_*.jpg"))), 20)
            self.assertEqual(saved_to.parent, admin_dir)
            self.assertFalse((root / "users").exists())

    def test_incorrect_password_does_not_capture(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            capture = Mock()
            with patch("builtins.input", return_value="wrong"):
                with self.assertRaises(PermissionError):
                    verifly.enroll_admin(root / "admin", root, capture)

            capture.assert_not_called()


if __name__ == "__main__":
    unittest.main()
