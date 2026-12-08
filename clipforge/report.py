"""Reports: JSON + Markdown + a self-contained HTML review page.

Every run writes three views of the same result into the output
directory, so the user can check the clips without re-running anything:

* ``report.json``: machine-readable, every clip with score components
  and reasons.
* ``report.md``: the same, readable in any text editor or on GitHub.
* ``review.html``: open it in a browser, watch each clip, see its
  score bar and the reasons it was picked, then keep or delete.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

from .probe import MediaInfo
from .segment import ClipCandidate


def _fmt_time(seconds: float) -> str:
    total = int(seconds)
    minutes, secs = divmod(total, 60)
    return f"{minutes}:{secs:02d}"


def build_report(
    source: MediaInfo,
    clips: list[tuple[ClipCandidate, str, MediaInfo]],
    mode: str,
    source_kind: str,
) -> dict:
    """Assemble the report payload shared by all three writers."""
    return {
        "tool": "clipforge",
        "version": "1.0.0",
        "source": {
            "file": source.path,
            "duration_seconds": round(source.duration, 1),
            "resolution": f"{source.width}x{source.height}",
            "transcript_source": source_kind,
        },
        "reframe_mode": mode,
        "clips": [
            {
                "rank": idx + 1,
                "file": Path(path).name,
                "start_seconds": round(cand.start, 2),
                "end_seconds": round(cand.end, 2),
                "duration_seconds": round(cand.duration, 1),
                "score": cand.score,
                "score_components": cand.components,
                "reasons": cand.reasons,
                "text": cand.text,
                "resolution": f"{info.width}x{info.height}",
            }
            for idx, (cand, path, info) in enumerate(clips)
        ],
    }


def write_json(report: dict, out_dir: Path) -> Path:
    path = out_dir / "report.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def write_markdown(report: dict, out_dir: Path) -> Path:
    lines = [
        "# ClipForge report",
        "",
        f"Source: `{report['source']['file']}` "
        f"({report['source']['duration_seconds']}s, "
        f"{report['source']['resolution']}, "
        f"transcript: {report['source']['transcript_source']})",
        f"Reframe mode: {report['reframe_mode']}",
        "",
        f"## Clips ({len(report['clips'])})",
        "",
    ]
    for clip in report["clips"]:
        lines.append(
            f"### {clip['rank']}. {clip['file']} — score {clip['score']}/100"
        )
        lines.append(
            f"{_fmt_time(clip['start_seconds'])} - {_fmt_time(clip['end_seconds'])} "
            f"({clip['duration_seconds']}s, {clip['resolution']})"
        )
        lines.append("")
        lines.append("Reasons: " + "; ".join(clip["reasons"]))
        if clip["text"]:
            lines.append("")
            lines.append(f"> {clip['text']}")
        lines.append("")
    path = out_dir / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_html(report: dict, out_dir: Path) -> Path:
    cards: list[str] = []
    for clip in report["clips"]:
        score = clip["score"]
        reasons = "".join(
            f"<li>{html.escape(r)}</li>" for r in clip["reasons"]
        )
        quote = (
            f"<blockquote>{html.escape(clip['text'])}</blockquote>"
            if clip["text"] else ""
        )
        cards.append(f"""
        <article class="card">
          <video src="{html.escape(clip['file'])}" controls preload="metadata"></video>
          <div class="body">
            <h2>Clip {clip['rank']} &middot; {score}/100</h2>
            <p class="meta">{html.escape(clip['file'])} &middot;
              {_fmt_time(clip['start_seconds'])} - {_fmt_time(clip['end_seconds'])}
              &middot; {clip['duration_seconds']}s &middot; {html.escape(clip['resolution'])}</p>
            <div class="bar"><span style="width:{score}%"></span></div>
            <ul>{reasons}</ul>
            {quote}
          </div>
        </article>""")
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ClipForge review &middot; {html.escape(Path(report['source']['file']).name)}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, sans-serif; background: #0f1115; color: #e8eaf0; }}
  header {{ padding: 28px 20px 8px; max-width: 1100px; margin: 0 auto; }}
  h1 {{ margin: 0 0 6px; font-size: 26px; }}
  header p {{ margin: 0; color: #9aa3b2; }}
  main {{ max-width: 1100px; margin: 0 auto; padding: 16px 20px 40px; display: grid;
         grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 20px; }}
  .card {{ background: #181b22; border: 1px solid #262b36; border-radius: 14px; overflow: hidden; }}
  video {{ width: 100%; aspect-ratio: 9 / 16; max-height: 480px; background: #000; display: block; }}
  .body {{ padding: 14px 16px 18px; }}
  h2 {{ margin: 0 0 4px; font-size: 17px; }}
  .meta {{ margin: 0 0 10px; color: #9aa3b2; font-size: 13px; }}
  .bar {{ height: 8px; background: #262b36; border-radius: 99px; overflow: hidden; margin-bottom: 12px; }}
  .bar span {{ display: block; height: 100%; background: linear-gradient(90deg, #7c5cff, #00d4a6); }}
  ul {{ margin: 0 0 10px; padding-left: 18px; color: #c6cddb; font-size: 14px; }}
  blockquote {{ margin: 0; padding: 10px 12px; background: #20242e; border-left: 3px solid #7c5cff;
               color: #c6cddb; font-size: 14px; border-radius: 0 8px 8px 0; }}
</style>
</head>
<body>
<header>
  <h1>ClipForge review</h1>
  <p>{html.escape(report['source']['file'])} &middot; {report['source']['duration_seconds']}s
  &middot; transcript: {html.escape(report['source']['transcript_source'])}
  &middot; reframe: {html.escape(report['reframe_mode'])} &middot; {len(report['clips'])} clips</p>
</header>
<main>
{''.join(cards)}
</main>
</body>
</html>"""
    path = out_dir / "review.html"
    path.write_text(page, encoding="utf-8")
    return path
