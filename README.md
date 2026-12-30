# audio-preprocessing-pipeline

[Dependencies](requirements.txt) · [License](LICENSE)

## Convert a recording collection

The converter reads the first audio stream of each local recording, mixes
it to mono and writes **new files**. The default is 16 kHz Ogg Vorbis in
`SOURCE/converted/`. Original files stay in place. This includes WebM
inputs that earlier versions removed after conversion.

Use Python 3.9+ and the FFmpeg executable on `PATH`. The audio converter
does not require PyTorch, model downloads or the `ffmpeg-python` wrapper.

```sh
python -m pip install -r requirements-convert.txt
ffmpeg -version
python convert_format_sampling.py -s "raw audio" -o prepared --format wav --peak-dbfs -3 --dry-run
python convert_format_sampling.py -s "raw audio" -o prepared --format wav --peak-dbfs -3 -w 2
```

The first conversion command only lists the plan. The second makes
16 kHz mono PCM16 WAV files with a peak near −3 dBFS. `--dry-run` and
`--help` also work before installing dependencies.

* Supported inputs include WAV, FLAC, WebM, MP3, M4A and Ogg. FFmpeg must
  support the input codec. Keep output on a filesystem supporting hard
  links. Allow temporary disk space for one mono float stream per worker.
* `--rate 22050` changes the sample rate. Choose `--format flac` or `wav` for
  lossless PCM16 output, or `ogg` for the original compressed format.
* Unless `--peak-dbfs` is set, no gain adjustment is requested. A target
  between −60 and 0 applies one gain per clip after resampling. Silence
  stays silent. Peaks can shift with lossy encoding. Peak matching does
  not equalize perceived loudness and can amplify quiet background noise.
* Subfolders and dots are preserved. If `take.1.wav` and `take.1.flac`
  would both produce `take.1.ogg`, the batch stops before conversion.
  Use `--keep-extension` for `take.1.wav.ogg` and `take.1.flac.ogg`.
  The error lists the remedy first, then the conflicting paths relative
  to the input and output directories.
* A file and a folder cannot share the same output path. For example,
  `take.wav` and `take.ogg/part.wav` would both require `take.ogg`.
  Rename the file or folder and check the plan again with `--dry-run`.
* Existing outputs are reported and never replaced. Other valid files
  still run. Exit 0 means success, 1 means at least one conversion failed
  or output exists, and 2 means an invalid plan or missing prerequisite.
  For a repeat run, choose a new output directory.

Run `python -m unittest -v test_conversion` to test with generated clips.

## Language identification and speech enhancement

These separate model-based tools need the full `requirements.txt` and
their pretrained checkpoints. Conversion alone does not run them.

```python
from lid_enhancement import AudioLIDEnhancer

ase = AudioLIDEnhancer(enable_enhancement=False)
print(ase('test.ogg'))
```

## References

Denoiser copied
from [fairseq](https://github.com/facebookresearch/fairseq/tree/main/examples/speech_synthesis/preprocessing/denoiser)
