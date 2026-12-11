"""
Transcribator — audio transcription with timestamps.

Usage:
    python transcribator.py <audio_file> [--lang ru-RU] [--output result.txt]

The audio is converted to OGG/Opus and sent to Groq Whisper (whisper-large-v3)
when GROQ_API_KEY is set: it detects the language by itself (English,
Russian, mixed) and returns per-phrase timestamps, so the result reads
"[01:26] text". Without the key, or if Groq fails, it falls back to the
Yandex SpeechKit v3 async API (plain paragraphs, no timestamps). SpeechKit's
own "auto" language mode mangled English into Cyrillic ("For the host's
position" → "Фаде Хосе Спозишн"), which is why Whisper goes first.
"""

import argparse
import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()

RECOGNIZE_URL = "https://stt.api.cloud.yandex.net:443/stt/v3/recognizeFileAsync"
RESULT_URL = "https://stt.api.cloud.yandex.net:443/stt/v3/getRecognition"
OPERATION_URL = "https://operation.api.cloud.yandex.net/operations/{}"
POLL_SECONDS = 1
MAX_WAIT_SECONDS = 15 * 60
PARAGRAPH_CHARS = 400  # start a new paragraph after this many characters


def find_ffmpeg() -> str:
    """Return ffmpeg path, searching common locations on Windows."""
    for candidate in ["ffmpeg", r"C:\ffmpeg\bin\ffmpeg.exe"]:
        try:
            subprocess.run(
                [candidate, "-version"],
                capture_output=True,
                check=True,
            )
            return candidate
        except (FileNotFoundError, subprocess.CalledProcessError):
            continue
    # Try to find via where
    result = subprocess.run(["where", "ffmpeg"], capture_output=True, text=True)
    if result.returncode == 0:
        return result.stdout.strip().splitlines()[0]
    raise RuntimeError(
        "ffmpeg not found. Please install ffmpeg and add it to PATH."
    )


def convert_to_opus(ffmpeg: str, input_path: str, output_path: str) -> None:
    """Convert any audio to compact OGG/Opus 16kHz mono for SpeechKit."""
    cmd = [
        ffmpeg, "-y", "-i", input_path,
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "libopus",
        "-b:a", "24k",
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg conversion failed:\n{result.stderr}")


def get_duration(ffmpeg: str, path: str) -> float:
    """Return audio duration in seconds using the original file."""
    cmd = [ffmpeg, "-i", path, "-f", "null", "-"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    for line in result.stderr.splitlines():
        if "Duration" in line:
            dur_str = line.strip().split("Duration:")[1].split(",")[0].strip()
            h, m, s = dur_str.split(":")
            return int(h) * 3600 + int(m) * 60 + float(s)
    raise RuntimeError("Could not determine audio duration.")


def _request(method: str, url: str, api_key: str, **kwargs) -> requests.Response:
    """HTTP request to SpeechKit with retries on network errors, 429 and 5xx."""
    headers = {"Authorization": f"Api-Key {api_key}"}
    last_error = ""
    for attempt in range(5):
        try:
            resp = requests.request(method, url, headers=headers, timeout=60, **kwargs)
        except requests.RequestException as e:
            last_error = f"network error: {e}"
            time.sleep(2 ** attempt)
            continue
        if resp.status_code == 200:
            return resp
        last_error = f"SpeechKit error {resp.status_code}: {resp.text}"
        if resp.status_code == 429 or resp.status_code >= 500:
            time.sleep(2 ** attempt)
            continue
        raise RuntimeError(last_error)
    raise RuntimeError(f"SpeechKit: too many retries ({last_error})")


def recognize(api_key: str, opus_path: str, lang: str) -> list[str]:
    """Run SpeechKit v3 async recognition and return utterances with punctuation."""
    with open(opus_path, "rb") as f:
        content = base64.b64encode(f.read()).decode()

    model = {
        "model": "general",
        "audioFormat": {"containerAudio": {"containerAudioType": "OGG_OPUS"}},
        "textNormalization": {
            "textNormalization": "TEXT_NORMALIZATION_ENABLED",
            "literatureText": True,
        },
    }
    if lang != "auto":
        model["languageRestriction"] = {
            "restrictionType": "WHITELIST",
            "languageCode": [lang],
        }

    resp = _request("POST", RECOGNIZE_URL, api_key,
                    json={"content": content, "recognitionModel": model})
    operation_id = resp.json()["id"]

    deadline = time.time() + MAX_WAIT_SECONDS
    while True:
        op = _request("GET", OPERATION_URL.format(operation_id), api_key).json()
        if op.get("done"):
            break
        if time.time() > deadline:
            raise RuntimeError("SpeechKit: recognition timed out.")
        time.sleep(POLL_SECONDS)
    if op.get("error"):
        raise RuntimeError(f"SpeechKit operation error: {op['error']}")

    resp = _request("GET", RESULT_URL, api_key, params={"operationId": operation_id})
    utterances = []
    for line in resp.text.splitlines():
        if not line.strip():
            continue
        result = json.loads(line).get("result", {})
        refinement = result.get("finalRefinement")
        if not refinement:
            continue
        alternatives = refinement.get("normalizedText", {}).get("alternatives", [])
        if alternatives and alternatives[0].get("text"):
            utterances.append(alternatives[0]["text"].strip())
    return utterances


def join_paragraphs(utterances: list[str]) -> str:
    """Group utterances into paragraphs of roughly PARAGRAPH_CHARS characters."""
    paragraphs = []
    current = ""
    for u in utterances:
        current = f"{current} {u}".strip()
        if len(current) >= PARAGRAPH_CHARS:
            paragraphs.append(current)
            current = ""
    if current:
        paragraphs.append(current)
    return "\n\n".join(paragraphs)


# ---------- Groq Whisper (primary): language auto-detect + timestamps ----------

GROQ_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
GROQ_MODEL = "whisper-large-v3"
# Groq takes files up to 25 MB; 24 kbit/s Opus is ~11 MB per hour, so cut
# longer recordings into hour-long pieces and shift their timestamps.
CHUNK_SECONDS = 60 * 60

LANGUAGE_NAMES = {
    "english": "английский", "russian": "русский", "kyrgyz": "кыргызский",
    "kazakh": "казахский", "uzbek": "узбекский", "arabic": "арабский",
    "turkish": "турецкий",
}


def fmt_timestamp(seconds: float) -> str:
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"[{h}:{m:02d}:{s:02d}]" if h else f"[{m:02d}:{s:02d}]"


def cut_chunk(ffmpeg: str, opus_path: str, start: float, out_path: str) -> None:
    cmd = [ffmpeg, "-y", "-ss", str(start), "-t", str(CHUNK_SECONDS),
           "-i", opus_path, "-c", "copy", out_path]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg chunking failed:\n{result.stderr}")


def groq_transcribe(groq_key: str, path: str, lang: str) -> tuple[list[tuple[float, str]], str]:
    """One file → ([(start_sec, text)], detected language)."""
    data = {"model": GROQ_MODEL, "response_format": "verbose_json"}
    if lang != "auto":
        data["language"] = lang.split("-")[0].lower()  # ru-RU → ru
    last_error = ""
    for attempt in range(4):
        with open(path, "rb") as f:
            try:
                resp = requests.post(
                    GROQ_URL,
                    headers={"Authorization": f"Bearer {groq_key}"},
                    data=data,
                    files={"file": (os.path.basename(path), f, "audio/ogg")},
                    timeout=300,
                )
            except requests.RequestException as e:
                last_error = f"network error: {e}"
                time.sleep(2 ** attempt)
                continue
        if resp.status_code == 200:
            body = resp.json()
            segments = [
                (float(seg.get("start", 0)), (seg.get("text") or "").strip())
                for seg in body.get("segments") or []
            ]
            return [s for s in segments if s[1]], body.get("language") or ""
        last_error = f"Groq error {resp.status_code}: {resp.text[:300]}"
        if resp.status_code == 429 or resp.status_code >= 500:
            time.sleep(2 ** attempt)
            continue
        break
    raise RuntimeError(last_error)


def transcribe_with_timestamps(ffmpeg: str, opus_path: str, lang: str, groq_key: str) -> str:
    duration = get_duration(ffmpeg, opus_path)
    lines: list[str] = []
    detected = ""
    with tempfile.TemporaryDirectory() as tmp:
        start = 0.0
        while start < duration:
            if duration <= CHUNK_SECONDS:
                piece = opus_path
            else:
                piece = os.path.join(tmp, f"chunk_{int(start)}.ogg")
                cut_chunk(ffmpeg, opus_path, start, piece)
            segments, language = groq_transcribe(groq_key, piece, lang)
            detected = detected or language
            lines += [f"{fmt_timestamp(start + t)} {text}" for t, text in segments]
            start += CHUNK_SECONDS
    header = LANGUAGE_NAMES.get(detected.lower(), detected)
    return (f"Язык: {header}\n\n" if header else "") + "\n".join(lines)


# ---------- Gemini 3.5 Transcribe: Kyrgyz (Whisper has no Kyrgyz at all) ----------

GEMINI_URL = "https://generativelanguage.googleapis.com"
GEMINI_MODEL = "models/gemini-3.5-transcribe"
# Gemini drops long stretches of speech in 17-minute pieces; 5 minutes held up.
GEMINI_CHUNK_SECONDS = 5 * 60


class GeminiQuotaError(RuntimeError):
    """Daily quota is used up: retrying today will not help."""


def silence_midpoints(ffmpeg: str, path: str) -> list[float]:
    cmd = [ffmpeg, "-i", path, "-af", "silencedetect=noise=-35dB:d=0.3", "-f", "null", "-"]
    err = subprocess.run(cmd, capture_output=True, text=True,
                         encoding="utf-8", errors="replace").stderr
    starts = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", err)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", err)]
    return [(s + e) / 2 for s, e in zip(starts, ends)]


def gemini_upload(key: str, path: str) -> dict:
    data = Path(path).read_bytes()
    start = requests.post(
        f"{GEMINI_URL}/upload/v1beta/files",
        headers={"x-goog-api-key": key, "X-Goog-Upload-Protocol": "resumable",
                 "X-Goog-Upload-Command": "start",
                 "X-Goog-Upload-Header-Content-Length": str(len(data)),
                 "X-Goog-Upload-Header-Content-Type": "audio/ogg"},
        json={"file": {"display_name": "audio"}}, timeout=60)
    start.raise_for_status()
    f = requests.post(start.headers["x-goog-upload-url"],
                      headers={"X-Goog-Upload-Command": "upload, finalize",
                               "X-Goog-Upload-Offset": "0"},
                      data=data, timeout=600).json()["file"]
    while f.get("state") == "PROCESSING":
        time.sleep(2)
        f = requests.get(f"{GEMINI_URL}/v1beta/{f['name']}",
                         headers={"x-goog-api-key": key}, timeout=60).json()
    return f


def gemini_words(key: str, path: str, offset: float,
                 languages: list[str]) -> list[tuple[float, float, str]]:
    """One piece → [(start, end, word with trailing punctuation)], shifted by offset."""
    f = gemini_upload(key, path)
    config = {"language_codes": languages,
              "mode": {"type": "verbatim", "timestamp_granularities": ["word"]}}
    body = {"model": GEMINI_MODEL,
            "input": [{"type": "audio", "uri": f["uri"], "mime_type": "audio/ogg"}],
            "generation_config": {"transcription_config": config}}
    try:
        for attempt in range(8):
            resp = requests.post(f"{GEMINI_URL}/v1beta/interactions",
                                 headers={"x-goog-api-key": key}, json=body, timeout=900)
            if resp.status_code == 200:
                break
            if resp.status_code == 429 and "per day" in resp.text:
                raise GeminiQuotaError(resp.text[:300])
            if resp.status_code in (429, 500, 503):
                # free tier: 10k audio tokens (~6.5 min) per minute
                time.sleep(30)
                continue
            raise RuntimeError(f"Gemini error {resp.status_code}: {resp.text[:300]}")
        else:
            raise RuntimeError(f"Gemini: too many retries ({resp.status_code})")
    finally:
        requests.delete(f"{GEMINI_URL}/v1beta/{f['name']}",
                        headers={"x-goog-api-key": key}, timeout=60)

    words = []
    for step in resp.json().get("steps") or []:
        for content in step.get("content") or []:
            raw = (content.get("text") or "").encode("utf-8")
            anns = [a for a in content.get("annotations") or [] if a.get("type") == "word_info"]
            for i, a in enumerate(anns):
                # start_index is a UTF-8 byte offset; slicing up to the next
                # word keeps the punctuation the model put after this one
                stop = anns[i + 1]["start_index"] if i + 1 < len(anns) else len(raw)
                text = raw[a["start_index"]:stop].decode("utf-8", "ignore").strip()
                words.append((offset + float(a["start_offset"].rstrip("s")),
                              offset + float(a["end_offset"].rstrip("s")), text))
    return words


def group_phrases(words: list[tuple[float, float, str]]) -> list[tuple[float, float, str]]:
    """Words → phrases: break on a pause, a sentence end, or after 20 s."""
    phrases, current, start, end = [], [], 0.0, 0.0
    for s, e, w in words:
        if current and (s - end > 1.5 or s - start > 20):
            phrases.append((start, end, " ".join(current)))
            current = []
        if not current:
            start = s
        current.append(w)
        end = e
        if re.search(r"[.?!…]$", w) and s - start > 4:
            phrases.append((start, end, " ".join(current)))
            current = []
    if current:
        phrases.append((start, end, " ".join(current)))
    return phrases


def transcribe_gemini(ffmpeg: str, opus_path: str, key: str,
                      passes: list[list[str]], progress=None) -> str:
    """Each pass is a language_codes list; later passes only fill the gaps of earlier ones.

    The language list acts as a filter: with ky-KG Russian speech is dropped,
    with auto-detect Kyrgyz is dropped. So mixed speech needs [["ky-KG"], []].
    """
    duration = get_duration(ffmpeg, opus_path)
    pauses = silence_midpoints(ffmpeg, opus_path)
    cuts = [0.0]
    while duration - cuts[-1] > GEMINI_CHUNK_SECONDS + 30:
        target = cuts[-1] + GEMINI_CHUNK_SECONDS
        near = [p for p in pauses if abs(p - target) < 20]
        cuts.append(min(near, key=lambda p: abs(p - target)) if near else target)
    cuts.append(duration)

    results: list[list[tuple[float, float, str]]] = [[] for _ in passes]
    total, done = len(passes) * (len(cuts) - 1), 0
    with tempfile.TemporaryDirectory() as tmp:
        for start, end in zip(cuts, cuts[1:]):
            piece = os.path.join(tmp, f"chunk_{int(start)}.ogg")
            cmd = [ffmpeg, "-y", "-ss", str(start), "-to", str(end),
                   "-i", opus_path, "-c", "copy", piece]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                raise RuntimeError(f"ffmpeg chunking failed:\n{result.stderr}")
            for i, languages in enumerate(passes):
                results[i] += group_phrases(gemini_words(key, piece, start, languages))
                done += 1
                if progress:
                    progress(done, total)

    phrases = results[0]
    for extra in results[1:]:
        def covered(s: float, e: float, base=list(phrases)) -> bool:
            overlap = sum(max(0.0, min(e, pe) - max(s, ps)) for ps, pe, _ in base)
            return overlap > 0.3 * max(e - s, 0.5)
        phrases = phrases + [p for p in extra if not covered(p[0], p[1])]

    lines = []
    for s, _, text in sorted(phrases):
        line = f"{fmt_timestamp(s)} {text}"
        if not lines or lines[-1] != line:
            lines.append(line)
    return "\n".join(lines)


def transcribe(audio_path: str, lang: str, api_key: str, verbose: bool = True,
               progress=None) -> str:
    """lang "ky" → Gemini only; otherwise Groq Whisper → Gemini → SpeechKit,
    each tried only if its key is set. progress(done, total) reports Gemini chunks."""
    ffmpeg = find_ffmpeg()
    gemini_key = os.getenv("GEMINI_API_KEY")
    groq_key = os.getenv("GROQ_API_KEY")

    with tempfile.TemporaryDirectory() as tmp:
        if verbose:
            print(f"Converting {audio_path} to OGG/Opus...")
        opus_path = os.path.join(tmp, "audio.ogg")
        convert_to_opus(ffmpeg, audio_path, opus_path)

        if verbose:
            duration = get_duration(ffmpeg, audio_path)
            print(f"Duration: {duration:.1f}s — recognizing...")

        if lang == "ky":
            if not gemini_key:
                raise RuntimeError("Для кыргызского нужен ключ Gemini.")
            text = transcribe_gemini(ffmpeg, opus_path, gemini_key, [["ky-KG"], []], progress)
            return f"Режим: кыргызский и смесь языков\n\n{text}" if text else ""

        if not (groq_key or gemini_key or api_key):
            raise RuntimeError("Не задан ни один ключ API (Groq, Gemini или Yandex).")
        errors = []
        if groq_key:
            try:
                return transcribe_with_timestamps(ffmpeg, opus_path, lang, groq_key)
            except Exception as e:
                errors.append(f"Groq: {e}")
                print(f"Groq Whisper failed ({e}); trying the next engine", file=sys.stderr)
        if gemini_key:
            try:
                codes = [] if lang == "auto" else [lang]
                return transcribe_gemini(ffmpeg, opus_path, gemini_key, [codes], progress)
            except Exception as e:
                errors.append(f"Gemini: {e}")
                print(f"Gemini failed ({e}); trying the next engine", file=sys.stderr)
        if api_key:
            return join_paragraphs(recognize(api_key, opus_path, lang))
        raise RuntimeError("; ".join(errors))


def main():
    parser = argparse.ArgumentParser(description="Transcribe audio via Yandex SpeechKit")
    parser.add_argument("audio", help="Path to audio file (m4a, mp3, wav, ogg, ...)")
    parser.add_argument("--lang", default="auto", help="Language code (default: auto)")
    parser.add_argument("--output", help="Output text file (default: <audio_name>.txt)")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress output")
    args = parser.parse_args()

    api_key = os.getenv("YANDEX_API_KEY")
    if not api_key:
        print("Error: YANDEX_API_KEY not set. Add it to .env file.", file=sys.stderr)
        sys.exit(1)

    audio_path = args.audio
    if not os.path.exists(audio_path):
        print(f"Error: file not found: {audio_path}", file=sys.stderr)
        sys.exit(1)

    output_path = args.output or str(Path(audio_path).with_suffix(".txt"))

    text = transcribe(audio_path, lang=args.lang, api_key=api_key, verbose=not args.quiet)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(text)

    if not args.quiet:
        print(f"\nSaved to: {output_path}")
    else:
        print(text)


if __name__ == "__main__":
    main()
