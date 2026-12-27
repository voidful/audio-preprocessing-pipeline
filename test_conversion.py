import shutil
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import soundfile as sf

from convert_format_sampling import convert, plan


class ConversionTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name).resolve()
        self.src = self.path / "raw audio"
        self.src.mkdir()
        self.out = self.src / "converted"
        self.file = self.src / "測試.1.wav"
        tone = np.sin(2 * np.pi * 440 * np.arange(8000) / 8000)
        sf.write(self.file, np.stack([tone, tone], axis=1) * 0.2, 8000)

    def preview(self, *args):
        program = Path(__file__).with_name("convert_format_sampling.py")
        return subprocess.run([sys.executable, "-S", str(program), "-s", str(self.src), "--dry-run", *args],
                              capture_output=True, text=True)

    def test_destination_below_a_file_is_rejected(self):
        blocker = self.path / "not-a-folder"
        blocker.write_bytes(b"keep")
        attempt = self.preview("-o", str(blocker / "missing"))
        self.assertEqual(attempt.returncode, 2)
        self.assertIn("--output", attempt.stderr)
        self.assertEqual(blocker.read_bytes(), b"keep")

    def test_aliases_to_the_same_destination_cannot_race(self):
        self.out.mkdir()
        (self.out / "one").mkdir()
        try:
            (self.out / "two").symlink_to("one", target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("directory symlinks are unavailable")
        for sub in ("one", "two"):
            (self.src / sub).mkdir()
            (self.src / sub / "take.wav").touch()
        for opts in ((), ("--keep-extension",)):
            attempt = self.preview(*opts)
            self.assertEqual(attempt.returncode, 2)
            self.assertIn("Rename", attempt.stderr)
            self.assertNotIn("--keep-extension", attempt.stderr)
            self.assertNotIn(str(self.path), attempt.stderr)
        self.assertEqual(list((self.out / "one").iterdir()), [])

    def test_action_before_relative_paths(self):
        self.file.with_suffix(".flac").touch()
        failure = self.preview()
        self.assertEqual(failure.returncode, 2)
        self.assertEqual(failure.stdout, "")
        self.assertIn("--keep-extension", failure.stderr.splitlines()[0])
        self.assertNotIn(str(self.path), failure.stderr)
        self.assertIn("測試.1.flac", failure.stderr)
        self.assertIn("測試.1.wav", failure.stderr)
        self.assertIn("測試.1.ogg", failure.stderr)
        self.assertEqual(self.preview("--keep-extension").returncode, 0)
        self.assertFalse(self.out.exists())

    def test_output_cannot_be_a_directory_for_another_clip(self):
        # One input sorts before the directory, the other sorts after it.
        for suffix in ("flac", "wav"):
            with self.subTest(suffix=suffix):
                child = self.src / "test.ogg" / "child.wav"
                child.parent.mkdir(exist_ok=True)
                child.touch()
                clip = self.src / f"test.{suffix}"
                clip.touch()
                attempt = self.preview()
                self.assertEqual(attempt.returncode, 2)
                self.assertIn("directory", attempt.stderr)
                self.assertIn("child.wav", attempt.stderr)
                self.assertIn(clip.name, attempt.stderr)
                self.assertNotIn(str(self.path), attempt.stderr)
                self.assertEqual(self.preview("--keep-extension").returncode, 0)
                self.assertFalse(self.out.exists())
                clip.unlink()

    def test_file_in_the_output_tree_blocks_a_folder(self):
        folder = self.src / "speaker"
        folder.mkdir()
        (folder / "clip.wav").touch()
        self.out.mkdir()
        marker = self.out / "speaker"
        marker.write_bytes(b"keep")
        attempt = self.preview()
        self.assertEqual(attempt.returncode, 2)
        self.assertIn("speaker", attempt.stderr)
        self.assertEqual(marker.read_bytes(), b"keep")
        self.assertEqual(list(self.out.iterdir()), [marker])

    def test_dry_run_and_collision(self):
        program = Path(__file__).with_name("convert_format_sampling.py")
        out = subprocess.check_output([sys.executable, "-S", str(program), "-s", str(self.src), "--dry-run"])
        self.assertIn("測試.1.ogg", out.decode())
        self.assertFalse(self.out.exists())
        self.file.with_suffix(".flac").touch()
        with self.assertRaisesRegex(ValueError, "keep-extension"):
            plan(self.src, self.out, "ogg")
        self.assertEqual(len(plan(self.src, self.out, "ogg", True)), 2)

    @unittest.skipUnless(shutil.which("ffmpeg"), "requires FFmpeg")
    def test_preview_counts_existing_outputs_without_writing(self):
        program = Path(__file__).with_name("convert_format_sampling.py")
        self.out.mkdir()
        old = self.out / self.file.with_suffix(".ogg").name
        old.write_bytes(b"keep")
        (self.src / "new.wav").touch()
        result = subprocess.run(
            [sys.executable, "-S", str(program), "-s", str(self.src), "--dry-run"],
            capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("2 planned: 1 new, 1 existing", result.stdout)
        self.assertEqual(old.read_bytes(), b"keep")
        self.assertFalse((self.out / "new.ogg").exists())

    def test_mono_and_gain(self):
        data = self.file.read_bytes()
        dest = self.out / self.file.name
        convert(self.file, dest, peak_dbfs=-3)
        y, rate = sf.read(dest)
        self.assertEqual((y.shape, rate), ((16000,), 16000))
        self.assertAlmostEqual(20 * np.log10(np.max(abs(y))), -3, places=3)
        self.assertEqual(self.file.read_bytes(), data)
        self.assertEqual(plan(self.src, self.out, "wav"), [(self.file, dest)])
        previous = dest.read_bytes()
        with self.assertRaises(FileExistsError):
            convert(self.file, dest)
        self.assertEqual(dest.read_bytes(), previous)

    @unittest.skipUnless(shutil.which("ffmpeg"), "requires FFmpeg")
    def test_silence_and_invalid(self):
        sf.write(self.file, np.zeros(8000), 8000)
        convert(self.file, self.out / "silent.flac", peak_dbfs=-6)
        self.assertFalse(sf.read(self.out / "silent.flac")[0].any())
        self.file.write_bytes(b"broken audio")
        with self.assertRaises(ValueError):
            convert(self.file, self.out / "bad.ogg")
        self.assertFalse((self.out / "bad.ogg").exists())


if __name__ == "__main__":
    unittest.main()
