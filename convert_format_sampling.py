"""Convert local recordings to mono audio without replacing source or output files."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unicodedata

EXTENSIONS = {".aac", ".aif", ".aiff", ".flac", ".m4a", ".mp3", ".oga", ".ogg", ".opus", ".wav", ".webm"}
FORMATS = {"ogg": ("OGG", "VORBIS"), "wav": ("WAV", "PCM_16"), "flac": ("FLAC", "PCM_16")}


def output_key(relative):
    return unicodedata.normalize("NFC", str(relative)).casefold()


def plan(src, output, fmt, keep_extension=False):
    if not src.is_dir():
        raise ValueError(f"Source directory not found: {src}")
    if src == output or output in src.parents:
        raise ValueError("Choose a separate output directory outside or below the source.")
    root = output.resolve()
    for component in (root, *root.parents):
        if os.path.lexists(component):
            if not component.is_dir():
                raise ValueError("Choose another --output directory. A file blocks the destination path.")
            break
    tasks, seen, parents = [], {}, {}
    for path in sorted(src.rglob("*")):
        if path.suffix.lower() not in EXTENSIONS or output in path.parents:
            continue
        if path.is_symlink() or not path.is_file():
            continue
        relative = path.relative_to(src)
        dest = output / relative
        dest = dest.with_name(f"{dest.name}.{fmt}") if keep_extension else dest.with_suffix(f".{fmt}")
        # Compare physical parent directories, including aliases inside the
        # destination. Keep the original relative paths for diagnostics.
        try:
            target = dest.parent.resolve().relative_to(root) / dest.name
        except ValueError:
            raise ValueError(f"Output directory points outside the destination: {dest.parent}") from None
        key = output_key(target)
        if key in seen:
            first = seen[key]
            hint = ("Try --keep-extension." if not keep_extension and first.suffix.lower() != path.suffix.lower()
                    else "Rename a file or folder.")
            raise ValueError(f"{hint}\nTwo inputs share one output.\n"
                             f"  {first}\n  {relative}\nOutput: {dest.relative_to(output)}")
        seen[key] = relative
        for parent in target.parents:
            if parent == Path("."):
                break
            parents.setdefault(output_key(parent), (parent, relative))
        tasks.append((path, dest))
    if not tasks:
        raise ValueError(f"No supported audio in {src}")
    # A worker cannot create a file that another worker needs as a folder.
    # Check both traversal orders before any output directory is created.
    for key, (parent, child) in parents.items():
        if key in seen:
            raise ValueError("Rename a file or folder.\n"
                             f"Output must be both a file and a directory: {parent}\n"
                             f"Inputs: {seen[key]}\n        {child}")
        if os.path.lexists(root / parent) and not (root / parent).is_dir():
            raise ValueError(f"Choose a new output directory.\nA file blocks the folder {parent} for {child}.")
    return tasks


def blocks(stream):
    import numpy as np
    stream.seek(0)
    while True:
        data = np.fromfile(stream, dtype="<f4", count=262144)
        if not data.size:
            return
        yield data


def convert(path, dest, rate=16000, peak_dbfs=None):
    import numpy as np
    import soundfile as sf

    if os.path.lexists(dest):
        raise FileExistsError(f"Output exists, choose another directory: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Use a bounded amount of RAM even for long clips. Decode once. A second
    # pass over the temporary samples applies one gain to the whole file.
    with tempfile.TemporaryFile() as pcm:
        result = subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-protocol_whitelist", "file,pipe",
            "-i", str(path.resolve()), "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(rate),
            "-f", "f32le", "pipe:1",
        ], stdout=pcm, stderr=subprocess.PIPE)
        if result.returncode:
            raise ValueError(result.stderr.decode(errors="replace").strip() or "FFmpeg failed")
        if pcm.tell() == 0:
            raise ValueError("No audio samples")
        peak = 0.0
        for data in blocks(pcm):
            if not np.isfinite(data).all():
                raise ValueError("Non-finite audio")
            peak = max(peak, float(np.abs(data).max()))
        gain = 10 ** (peak_dbfs / 20) / peak if peak_dbfs is not None and peak else 1.0
        container, subtype = FORMATS[dest.suffix.lower()[1:]]
        with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
            tmp = Path(folder) / dest.name
            with sf.SoundFile(tmp, "w", samplerate=rate, channels=1,
                              format=container, subtype=subtype) as audio:
                for data in blocks(pcm):
                    audio.write(data * gain)
            info = sf.info(tmp)
            if info.channels != 1 or info.samplerate != rate or info.frames <= 0:
                raise ValueError("Unexpected output channel count, rate or length")
            # Publish only a finished file. link() fails if a competing process
            # has created the destination since the initial check.
            os.link(tmp, dest)
    return f"{info.frames} samples, {rate} Hz, mono, gain {gain:.4g}x"


def audio_file_preprocessing_op(file_path):
    """Single-file helper for callers of the original WebM converter."""
    path = Path(file_path)
    return convert(path, path.with_suffix(".ogg"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-s", "--src", type=Path, default=Path("data"), help="Source directory (recursive)")
    parser.add_argument("-o", "--output", type=Path, help="Destination (default: SRC/converted)")
    parser.add_argument("-w", "--workers", type=int, default=2, help="Number of simultaneous conversions")
    parser.add_argument("--format", choices=FORMATS, default="ogg")
    parser.add_argument("--rate", type=int, default=16000, help="Output sample rate in Hz")
    parser.add_argument("--peak-dbfs", type=float, help="Set each non-silent peak before encoding, e.g. -3")
    parser.add_argument("--keep-extension", action="store_true", help="Use clip.wav.ogg instead of clip.ogg")
    parser.add_argument("--dry-run", action="store_true", help="List input and output paths without writing")
    args = parser.parse_args()
    if args.workers < 1 or args.rate < 1:
        parser.error("--workers and --rate must be positive")
    if args.peak_dbfs is not None and not -60 <= args.peak_dbfs <= 0:
        parser.error("--peak-dbfs must be between -60 and 0")
    try:
        src = args.src.resolve()
        output = (args.output or src / "converted").resolve()
        tasks = plan(src, output, args.format, args.keep_extension)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
    if args.dry_run:
        existing = 0
        for source, dest in tasks:
            exists = os.path.lexists(dest)
            existing += int(exists)
            print(f"{source} -> {dest}" + (" [exists]" if exists else ""))
        peak = "unchanged gain" if args.peak_dbfs is None else f"peak target {args.peak_dbfs} dBFS"
        print(f"{len(tasks)} planned: {len(tasks) - existing} new, {existing} existing. "
              f"Mono {args.rate} Hz, {peak}.")
        return int(existing > 0)
    if not shutil.which("ffmpeg"):
        parser.error("Install the FFmpeg executable and put it on PATH.")
    try:
        import numpy  # noqa: F401
        import soundfile  # noqa: F401
    except (ImportError, OSError) as exc:
        parser.error(f"{exc}. Install requirements-convert.txt")

    def run(task):
        source, dest = task
        try:
            summary = convert(source, dest, args.rate, args.peak_dbfs)
            return True, f"{source} -> {dest} ({summary})"
        except (OSError, RuntimeError, ValueError) as exc:
            return False, f"{source}: {exc}"

    failures = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for success, message in pool.map(run, tasks):
            if success:
                print(message)
            else:
                print(f"ERROR {message}", file=sys.stderr)
                failures += 1
    print(f"{len(tasks) - failures} converted, {failures} failed. Sources preserved.")
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
