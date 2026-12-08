# ClipForge

**Free, local-first AI clipper: an open-source OpusClip alternative.**

Drop in a long video. Get ranked vertical 9:16 shorts with burned-in
captions, ready for TikTok, Shorts and Reels. Everything runs on your
own machine: no uploads, no accounts, no subscriptions, no per-minute
billing, no watermark, no expiring exports.

## The problem

OpusClip charges $15-29/month and bills by the minute of source video
uploaded: a 60-minute podcast costs 60 credits whether you keep one
clip or twenty, and the free tier watermarks every export and stops
letting you download clips after 3 days. Creators keep asking for a
free way out: AutoClip (21,333 stars, +4,876 in the week to Dec 3,
2026), Clips Kitty, PeakCut and SupoClip all surged in late 2026 on
exactly this complaint, and roundups from the same weeks repeat the
same grievances (credits run out too fast, free exports expire,
cancellation friction, ~20% one-star Trustpilot reviews about support
and upsells).

ClipForge is the lightest answer to that problem: **Python standard
library + ffmpeg only**. No Docker, no API keys, no model download
required to start. Transcription is an optional add-on, and the
scoring engine is fully transparent: every clip ships with the
reasons it was picked.

## How it works

1. **Probe** the video with ffprobe (duration, resolution, audio).
2. **Analyse the audio**: silence spans, speech spans, and per-second
   loudness, all computed locally.
3. **Get a transcript** (in this order): a `--transcript` SRT/VTT
   file if you pass one, local Whisper (`faster-whisper`) if it is
   installed, otherwise audio-only mode.
4. **Score candidate windows** on five visible components: hook (35),
   energy (25), speech density (15), completeness (15), length fit
   (10). Windows always start and end on sentence boundaries.
5. **Render** each picked clip vertical (1080x1920) with burned-in
   captions and loudness normalisation, then write `report.json`,
   `report.md` and a `review.html` page to preview everything.

## Install

Requirements: Python 3.10+ and ffmpeg (which provides `ffmpeg` and
`ffprobe`).

```bash
# Ubuntu / Debian
sudo apt install ffmpeg

# macOS
brew install ffmpeg

# Clone and check
git clone https://github.com/muhammadhaim0786/clipforge.git
cd clipforge
python3 -m clipforge --check
```

Optional, for transcription (fully offline, model downloads on first
use, `tiny` is about 75 MB):

```bash
pip install faster-whisper
```

ClipForge decodes audio itself and hands raw samples to Whisper, so
the known faster-whisper 1.2.1 / PyAV 19 incompatibility (PyAV 19
dropped the `metadata_errors` argument) does not affect it.

## Usage

```bash
# Basic: 5 clips from a podcast, transcript via local Whisper
python3 -m clipforge podcast.mp4

# Use your own transcript (YouTube auto-captions work fine)
python3 -m clipforge talk.mp4 --transcript talk.srt --count 3

# No transcription at all: clip from audio energy and speech spans
python3 -m clipforge stream.mp4 --no-whisper

# Shorter clips, centre-crop instead of blurred background
python3 -m clipforge video.mp4 --min-secs 20 --max-secs 45 --target-secs 30 --mode crop

# Bigger Whisper model for better transcripts
python3 -m clipforge video.mp4 --whisper-model base --lang en
```

Options: `--out` (default `clips/`), `--count` (default 5),
`--min-secs` (30), `--max-secs` (90), `--target-secs` (45),
`--mode blur|crop` (blur), `--no-captions`, `--lang`.

Output, per clip: `clip-01.mp4` etc, plus `report.json`,
`report.md` and `review.html` in the output directory. Open
`review.html` in a browser to watch each clip with its score and the
reasons it was picked.

## Why a clip was picked

Every clip carries its score breakdown, for example:

```
clip-02.mp4 — score 78.4/100 — 0:42-1:24 (42s)
Reasons: opens with a question; hook words: secret, stop;
high energy (-18 dB vs -26 dB average); near target length (42s)
```

Audio-only clips say so plainly in their reasons, and score on
energy, speech density and length fit only.

## How it compares

| Tool | Price | Needs | Uploads video |
| --- | --- | --- | --- |
| ClipForge | Free, MIT | Python + ffmpeg | Never |
| OpusClip Pro | $29/mo, 300 min | Account | Yes |
| Klap | $29/mo | Account | Yes |
| Vizard | $29/mo, 600 min | Account | Yes |
| AutoClip | Free, MIT | Docker or Python + keys | No |

ClipForge trades the cloud LLM's clip judgement for a transparent,
explainable scorer and zero setup. If you want LLM-picked clips,
AutoClip and SupoClip are excellent heavier alternatives.

## Development and tests

```bash
# Unit tests (stdlib only, no deps needed)
python3 -m unittest discover -s tests -v

# Build the fixture video (needs the hatch tts CLI, or use --tones)
python3 tools/make_test_video.py

# Full end-to-end smoke test (needs faster-whisper)
python3 tests/smoke_test.py
```

## License

MIT. See [LICENSE](LICENSE).
