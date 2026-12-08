"""Command line interface.

Pipeline, in order:

1. Probe the input with ffprobe (rejects unreadable files early).
2. Extract 16 kHz mono audio and analyse it: silence spans, speech
   spans, per-second loudness.
3. Get a transcript, in this order: a --transcript file if given,
   local Whisper if installed, otherwise audio-only mode.
4. Build and score candidate windows, pick the best non-overlapping
   ones.
5. Render each clip vertical (9:16) with burned-in captions, then
   write report.json, report.md and review.html.

Exit codes: 0 success, 2 bad arguments or unreadable input, 3 missing
ffmpeg/ffprobe, 4 transcription requested but failed.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

from . import __version__
from .audio import AudioAnalysis, AudioError, detect_silence, energy_curve, extract_wav, speech_spans
from .probe import ProbeError, check_tools, probe
from .render import RenderError, render_clip
from .report import build_report, write_html, write_json, write_markdown
from .segment import (
    build_audio_candidates,
    build_transcript_candidates,
    pick_best,
    split_sentences,
)
from .transcribe import (
    TranscriptError,
    TranscriptSegment,
    parse_transcript,
    split_cues,
    transcribe_with_whisper,
    write_ass,
)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="clipforge",
        description=(
            "Free, local-first AI clipper: turn a long video into ranked "
            "vertical shorts with captions. No uploads, no subscription."
        ),
    )
    parser.add_argument("input", nargs="?", help="long video to clip (mp4, mkv, mov, webm, ...)")
    parser.add_argument("--transcript", metavar="FILE.srt|.vtt",
                        help="use this transcript instead of transcribing")
    parser.add_argument("--out", "-o", default="clips",
                        help="output directory (default: clips)")
    parser.add_argument("--count", "-n", type=int, default=5,
                        help="how many clips to produce (default: 5)")
    parser.add_argument("--min-secs", type=float, default=30.0,
                        help="shortest clip in seconds (default: 30)")
    parser.add_argument("--max-secs", type=float, default=90.0,
                        help="longest clip in seconds (default: 90)")
    parser.add_argument("--target-secs", type=float, default=45.0,
                        help="ideal clip length in seconds (default: 45)")
    parser.add_argument("--mode", choices=["blur", "crop"], default="blur",
                        help="vertical reframe: blurred background (default) or centre crop")
    parser.add_argument("--whisper-model", default="tiny",
                        help="local Whisper model size: tiny, base, small, ... (default: tiny)")
    parser.add_argument("--no-whisper", action="store_true",
                        help="skip transcription entirely, clip from audio only")
    parser.add_argument("--no-captions", action="store_true",
                        help="do not burn captions into the clips")
    parser.add_argument("--lang", default=None,
                        help="transcription language code, e.g. en, ur (default: auto-detect)")
    parser.add_argument("--check", action="store_true",
                        help="check ffmpeg, ffprobe and faster-whisper, then exit")
    parser.add_argument("--version", action="version", version=f"clipforge {__version__}")
    return parser.parse_args(argv)


def check_command() -> int:
    tools = check_tools()
    print("ClipForge dependency check")
    for name, ok in tools.items():
        print(f"  {'OK  ' if ok else 'MISS'} {name}")
    if not tools["ffmpeg"] or not tools["ffprobe"]:
        print("Install ffmpeg (which provides ffmpeg and ffprobe) and re-run.")
        return 3
    if not tools["faster-whisper"]:
        print("Note: faster-whisper is not installed, so transcription is off.")
        print("  pip install faster-whisper   (or pass --transcript FILE.srt)")
        print("Audio-only clipping still works.")
    return 0


def run(args: argparse.Namespace) -> int:
    if args.input is None:
        print("error: an input video is required", file=sys.stderr)
        return 2
    input_path = args.input
    if not os.path.isfile(input_path):
        print(f"error: no such file: {input_path}", file=sys.stderr)
        return 2
    if args.count < 1:
        print("error: --count must be at least 1", file=sys.stderr)
        return 2
    if not (0 < args.min_secs <= args.target_secs <= args.max_secs):
        print("error: need 0 < --min-secs <= --target-secs <= --max-secs", file=sys.stderr)
        return 2

    try:
        media = probe(input_path)
    except ProbeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"Source: {media.width}x{media.height}, {media.duration:.1f}s"
          + ("" if media.has_audio else ", no audio track"))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not media.has_audio:
        print("error: the video has no audio track, nothing to score", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="clipforge-") as tmp:
        wav_path = os.path.join(tmp, "audio.wav")
        try:
            extract_wav(input_path, wav_path)
            silences = detect_silence(input_path)
            energy = energy_curve(wav_path)
        except AudioError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        audio = AudioAnalysis(
            wav_path=wav_path,
            silences=silences,
            speech=speech_spans(silences, media.duration),
            energy=energy,
        )
        print(f"Audio: {len(audio.speech)} speech spans, "
              f"{len(silences)} silences detected")

        # Transcript: file first, then local Whisper, then audio-only.
        segments = None
        source_kind = "audio-only"
        if args.transcript:
            try:
                segments = parse_transcript(args.transcript)
            except TranscriptError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 2
            source_kind = f"file:{Path(args.transcript).name}"
            print(f"Transcript: {len(segments)} cues from {args.transcript}")
        elif not args.no_whisper:
            tools = check_tools()
            if tools["faster-whisper"]:
                print(f"Transcribing with local Whisper ({args.whisper_model})...")
                try:
                    segments = transcribe_with_whisper(
                        wav_path, model=args.whisper_model, language=args.lang
                    )
                except TranscriptError as exc:
                    print(f"error: {exc}", file=sys.stderr)
                    return 4
                source_kind = f"whisper-{args.whisper_model}"
                print(f"Transcript: {len(segments)} segments from local Whisper")
            else:
                print("faster-whisper not installed: running audio-only mode.")
                print("  pip install faster-whisper to enable transcript scoring.")
        else:
            print("Audio-only mode (--no-whisper).")

        if segments:
            sentences = split_sentences(segments)
            candidates = build_transcript_candidates(
                sentences, audio, args.min_secs, args.max_secs, args.target_secs
            )
        else:
            candidates = build_audio_candidates(
                audio, media.duration, args.min_secs, args.max_secs, args.target_secs
            )
        if not candidates:
            print("error: no clip window fits the length limits for this video. "
                  "Try a shorter --min-secs or a longer --max-secs.", file=sys.stderr)
            return 2
        picked = pick_best(candidates, args.count)
        print(f"Scored {len(candidates)} candidate windows, picked {len(picked)}")

        rendered: list[tuple[object, str, object]] = []
        for idx, cand in enumerate(picked, start=1):
            clip_name = f"clip-{idx:02d}.mp4"
            clip_path = out_dir / clip_name
            srt_path = None
            if segments and not args.no_captions:
                clip_segments = [
                    s for s in segments
                    if s.end > cand.start and s.start < cand.end
                ]
                if clip_segments:
                    # Captions run on the clip's own timeline, which
                    # starts at 0, so shift every cue back by the
                    # clip start. Cues that start before the clip
                    # begin at 0.
                    shifted = [
                        TranscriptSegment(
                            max(0.0, s.start - cand.start),
                            max(0.0, s.end - cand.start),
                            s.text,
                        )
                        for s in clip_segments
                    ]
                    shifted = [s for s in shifted if s.end > 0]
                    srt_path = os.path.join(tmp, f"clip-{idx:02d}.ass")
                    write_ass(split_cues(shifted), srt_path)
            try:
                info = render_clip(
                    input_path, str(clip_path), cand.start, cand.end,
                    mode=args.mode, sub_path=srt_path,
                    with_captions=not args.no_captions,
                )
            except RenderError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 2
            print(f"  [{idx}/{len(picked)}] {clip_name}  "
                  f"{cand.start:.1f}s-{cand.end:.1f}s  score {cand.score}/100  "
                  f"{info.width}x{info.height}")
            rendered.append((cand, str(clip_path), info))

    report = build_report(media, rendered, args.mode, source_kind)
    write_json(report, out_dir)
    write_markdown(report, out_dir)
    write_html(report, out_dir)
    print(f"Done: {len(rendered)} clips in {out_dir}/ "
          f"(report.json, report.md, review.html)")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.check:
        return check_command()
    try:
        return run(args)
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
