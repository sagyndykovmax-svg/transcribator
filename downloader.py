"""
Download audio from video links (YouTube, Shorts, Instagram, Threads,
Facebook, TikTok and other sites supported by yt-dlp).
"""

import os

import yt_dlp

MAX_LINK_SECONDS = 3 * 60 * 60  # SpeechKit v3 accepts up to 4 hours

# Optional Netscape-format cookies file for sites that require login
# (Instagram, sometimes YouTube on server IPs)
COOKIES_FILE = os.getenv("YTDLP_COOKIES")


class DownloadError(Exception):
    """Raised with a user-facing reason when a link can't be downloaded."""


def download_audio(url: str, out_dir: str) -> tuple[str, str]:
    """Download the audio track of a video link. Returns (path, title)."""
    opts = {
        "format": "bestaudio/best",
        "outtmpl": os.path.join(out_dir, "media.%(ext)s"),
        "noplaylist": True,
        "playlist_items": "1",
        "quiet": True,
        "no_warnings": True,
        "socket_timeout": 30,
        "retries": 3,
    }
    if COOKIES_FILE and os.path.exists(COOKIES_FILE):
        opts["cookiefile"] = COOKIES_FILE

    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
            if info and info.get("_type") == "playlist":
                entries = [e for e in info.get("entries") or [] if e]
                info = entries[0] if entries else None
            if not info:
                raise DownloadError("По ссылке не нашлось видео.")

            duration = info.get("duration")
            if duration and duration > MAX_LINK_SECONDS:
                raise DownloadError(
                    f"Видео слишком длинное. Максимум — {MAX_LINK_SECONDS // 3600} часа."
                )

            info = ydl.process_ie_result(info, download=True)
            downloads = info.get("requested_downloads") or [{}]
            path = downloads[0].get("filepath") or ydl.prepare_filename(info)
    except yt_dlp.utils.DownloadError as e:
        msg = str(e).lower()
        if any(s in msg for s in ("login", "sign in", "private", "cookies", "rate-limit")):
            raise DownloadError(
                "Сайт не даёт скачать это видео без входа в аккаунт "
                "(закрытый профиль или ограничение платформы). "
                "Скачайте видео и отправьте его боту файлом."
            ) from e
        if "unsupported url" in msg:
            raise DownloadError("Этот сайт не поддерживается.") from e
        raise

    if not path or not os.path.exists(path):
        raise DownloadError("Не удалось скачать видео по ссылке.")
    return path, info.get("title") or ""
