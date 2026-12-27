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
