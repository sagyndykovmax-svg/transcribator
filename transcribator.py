"""
Transcribator — audio transcription via Yandex SpeechKit.

Usage:
    python transcribator.py <audio_file> [--lang ru-RU] [--output result.txt]

The audio is converted to OGG/Opus and sent to the Yandex SpeechKit v3
asynchronous recognition API, which returns text with punctuation.
"""

import argparse
import base64
import json
import os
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


def transcribe(audio_path: str, lang: str, api_key: str, verbose: bool = True) -> str:
    ffmpeg = find_ffmpeg()

    with tempfile.TemporaryDirectory() as tmp:
        if verbose:
            print(f"Converting {audio_path} to OGG/Opus...")
        opus_path = os.path.join(tmp, "audio.ogg")
        convert_to_opus(ffmpeg, audio_path, opus_path)

        if verbose:
            duration = get_duration(ffmpeg, audio_path)
            print(f"Duration: {duration:.1f}s — recognizing...")

        utterances = recognize(api_key, opus_path, lang)

    return join_paragraphs(utterances)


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
