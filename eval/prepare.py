"""
Build the reference set for engine comparison (PLAN.md, step 1).

    python eval/prepare.py split    # eval/data/raw/* -> 20-60 s clips + manifest
    python eval/prepare.py draft    # optional Groq drafts to speed up manual transcription
    python eval/prepare.py status   # how much is transcribed and labelled

Layout (eval/data/ is git-ignored: these are candidates' voices):
    raw/            original recordings, any format ffmpeg reads
    audio/<id>.wav  16 kHz mono clips
    refs/<id>.txt   manual transcript, written by a human
    refs/<id>.draft.txt  machine draft, only a starting point
    manifest.csv    id, source, start, end, duration, group, lang, notes
                    group: clean | noisy | mixed;  lang: ky | ru | mix
"""

import argparse
import csv
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW, AUDIO, REFS = DATA / "raw", DATA / "audio", DATA / "refs"
MANIFEST = DATA / "manifest.csv"
FIELDS = ["id", "source", "start", "end", "duration", "group", "lang", "notes"]
GROUPS = {"clean", "noisy", "mixed"}
LANGS = {"ky", "ru", "mix"}

MIN_CLIP, MAX_CLIP, DROP_TAIL = 20.0, 60.0, 5.0

sys.path.insert(0, str(ROOT.parent))
from transcribator import convert_to_opus, find_ffmpeg, get_duration  # noqa: E402


def read_manifest() -> list[dict]:
    if not MANIFEST.exists():
        return []
    with open(MANIFEST, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_manifest(rows: list[dict]) -> None:
    with open(MANIFEST, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def silence_midpoints(ffmpeg: str, path: Path) -> list[float]:
    cmd = [ffmpeg, "-i", str(path), "-af", "silencedetect=noise=-35dB:d=0.3",
           "-f", "null", "-"]
    err = subprocess.run(cmd, capture_output=True, text=True,
                         encoding="utf-8", errors="replace").stderr
    starts = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", err)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", err)]
    return [(s + e) / 2 for s, e in zip(starts, ends)]


def plan_cuts(duration: float, pauses: list[float]) -> list[tuple[float, float]]:
    """Cut at the last pause inside [start+MIN, start+MAX], or hard at start+MAX."""
    cuts, start = [], 0.0
    while duration - start > MAX_CLIP:
        inside = [p for p in pauses if start + MIN_CLIP <= p <= start + MAX_CLIP]
        end = inside[-1] if inside else start + MAX_CLIP
        cuts.append((start, end))
        start = end
    if duration - start >= DROP_TAIL:
        cuts.append((start, duration))
    return cuts


def cmd_split(_args) -> None:
    ffmpeg = find_ffmpeg()
    AUDIO.mkdir(parents=True, exist_ok=True)
    REFS.mkdir(parents=True, exist_ok=True)
    rows = read_manifest()
    done_sources = {r["source"] for r in rows}

    sources = sorted(p for p in RAW.glob("*") if p.is_file()) if RAW.exists() else []
    if not sources:
        print(f"Put recordings into {RAW} first.")
        return

    for src in sources:
        if src.name in done_sources:
            continue
        duration = get_duration(ffmpeg, str(src))
        stem = re.sub(r"\W+", "_", src.stem).strip("_") or "rec"
        cuts = plan_cuts(duration, silence_midpoints(ffmpeg, src))
        for i, (start, end) in enumerate(cuts, 1):
            clip_id = f"{stem}_{i:02d}"
            out = AUDIO / f"{clip_id}.wav"
            cmd = [ffmpeg, "-y", "-ss", f"{start:.2f}", "-to", f"{end:.2f}",
                   "-i", str(src), "-vn", "-ac", "1", "-ar", "16000", str(out)]
            res = subprocess.run(cmd, capture_output=True, text=True,
                                 encoding="utf-8", errors="replace")
            if res.returncode != 0:
                raise RuntimeError(f"ffmpeg failed on {src.name}:\n{res.stderr[-500:]}")
            rows.append({"id": clip_id, "source": src.name, "start": f"{start:.2f}",
                         "end": f"{end:.2f}", "duration": f"{end - start:.2f}",
                         "group": "", "lang": "", "notes": ""})
        print(f"{src.name}: {duration:.0f} s -> {len(cuts)} clips")

    write_manifest(rows)
    print(f"\nManifest: {MANIFEST}\nFill in group and lang, then write refs/<id>.txt.")


def cmd_draft(args) -> None:
    from transcribator import groq_transcribe

    key = os.getenv("GROQ_API_KEY")
    if not key:
        sys.exit("GROQ_API_KEY is not set.")
    ffmpeg = find_ffmpeg()
    for row in read_manifest():
        ref, draft = REFS / f"{row['id']}.txt", REFS / f"{row['id']}.draft.txt"
        if ref.exists() or (draft.exists() and not args.force):
            continue
        with tempfile.TemporaryDirectory() as tmp:
            opus = os.path.join(tmp, "clip.ogg")
            convert_to_opus(ffmpeg, str(AUDIO / f"{row['id']}.wav"), opus)
            segments, language = groq_transcribe(key, opus, args.lang)
        draft.write_text(" ".join(t for _, t in segments) + "\n", encoding="utf-8")
        print(f"{row['id']}: draft written ({language or '?'})")


def cmd_status(_args) -> None:
    rows = read_manifest()
    if not rows:
        print("No clips yet: run `split`.")
        return
    total = done = 0.0
    n_done, unlabelled = 0, []
    by_group: dict[str, list[float]] = {}
    for r in rows:
        dur = float(r["duration"])
        total += dur
        if r["group"] not in GROUPS or r["lang"] not in LANGS:
            unlabelled.append(r["id"])
        ref = REFS / f"{r['id']}.txt"
        if ref.exists() and ref.read_text(encoding="utf-8").strip():
            done += dur
            n_done += 1
            by_group.setdefault(r["group"] or "?", []).append(dur)

    print(f"Clips: {len(rows)}, {total / 60:.1f} min of audio")
    print(f"Transcribed: {n_done} clips, {done / 60:.1f} min (target: 10-15 min, 20-30 clips)")
    for g in sorted(by_group):
        print(f"  {g}: {len(by_group[g])} clips, {sum(by_group[g]) / 60:.1f} min")
    if unlabelled:
        print(f"Missing group/lang: {len(unlabelled)} - {', '.join(unlabelled[:10])}"
              + (" ..." if len(unlabelled) > 10 else ""))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("split", help="cut raw recordings into clips")
    d = sub.add_parser("draft", help="Groq drafts for clips without a transcript")
    d.add_argument("--lang", default="auto", help="language code, e.g. ky (default: auto)")
    d.add_argument("--force", action="store_true", help="overwrite existing drafts")
    sub.add_parser("status", help="progress report")
    args = p.parse_args()
    {"split": cmd_split, "draft": cmd_draft, "status": cmd_status}[args.cmd](args)


if __name__ == "__main__":
    main()
