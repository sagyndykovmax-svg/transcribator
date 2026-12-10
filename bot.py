"""
Telegram bot for audio transcription (Groq Whisper, Gemini for Kyrgyz, SpeechKit fallback).
Handles voice messages, audio and video files, and video links.
"""

import asyncio
import io
import logging
import os
import re
import tempfile

from dotenv import load_dotenv
from telegram import Message, Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters, ContextTypes

load_dotenv()

from downloader import DownloadError, download_audio  # noqa: E402 (reads env on import)
from transcribator import GeminiQuotaError, transcribe, get_duration, find_ffmpeg  # noqa: E402

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)
# httpx logs every request URL, which includes the bot token
logging.getLogger("httpx").setLevel(logging.WARNING)

YANDEX_API_KEY = os.getenv("YANDEX_API_KEY")
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")

MAX_FILE_MB = 20  # Telegram Bot API limit for downloads
TEXT_AS_FILE_CHARS = 1000  # send as .txt file if longer
URL_RE = re.compile(r"https?://\S+")


def seconds_to_human(seconds: float) -> str:
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds} сек"
    m, s = divmod(seconds, 60)
    return f"{m} мин {s} сек" if s else f"{m} мин"


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Привет! Я транскрибирую аудио и видео в текст.\n\n"
        "Отправь мне:\n"
        "— голосовое сообщение или аудиофайл\n"
        "— видео или кружок\n"
        "— ссылку на видео: YouTube, Shorts, Instagram, Threads, Facebook, TikTok\n\n"
        f"Максимальный размер файла: {MAX_FILE_MB} МБ.\n\n"
        "Язык определяется автоматически (русский, английский и др.), "
        "в тексте — тайм-коды [мм:сс] к каждой фразе.\n\n"
        "/ky — режим для кыргызской речи (в том числе вперемешку с русским)\n"
        "/auto — обратно к автоопределению\n"
        "/help — помощь"
    )


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Как пользоваться:\n\n"
        "1. Отправь голосовое, аудио, видео или ссылку на видео\n"
        "2. Дождись транскрибации\n"
        "3. Получи текст\n\n"
        "Если текст длинный — он придёт как файл .txt, удобный для копирования.\n\n"
        "Поддерживаемые форматы:\n"
        "m4a, mp3, ogg, opus, wav, flac, mp4, mov, webm и другие\n\n"
        "Ограничения:\n"
        f"— Максимальный размер файла: {MAX_FILE_MB} МБ "
        "(для больших видео отправь ссылку)\n"
        "— Видео по ссылке: до 3 часов\n"
        "— Закрытые профили и аккаунты не поддерживаются\n"
        "— Язык определяется автоматически, один на всю запись: если в записи "
        "смешаны языки, вторая часть может прийти переводом\n\n"
        "Кыргызский: включи /ky перед отправкой записи. Режим запоминается, "
        "выключить — /auto. Распознаёт кыргызскую и русскую речь, но работает "
        "медленнее (длинная запись — до нескольких минут на 10 минут аудио) "
        "и с дневным лимитом.\n\n"
        "По вопросам: @sagyndykovmax"
    )


async def cmd_ky(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    context.chat_data["lang"] = "ky"
    await update.message.reply_text(
        "Режим: кыргызский. Отправь запись — распознаю кыргызскую и русскую речь.\n"
        "Вернуться к автоопределению: /auto"
    )


async def cmd_auto(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    context.chat_data["lang"] = "auto"
    await update.message.reply_text("Режим: автоопределение языка.")


async def transcribe_and_reply(message: Message, media_path: str, lang: str,
                               title: str = "") -> None:
    """Report duration, transcribe the file and send the text back."""
    try:
        ffmpeg = find_ffmpeg()
        duration = await asyncio.to_thread(get_duration, ffmpeg, media_path)
        duration_str = seconds_to_human(duration)
        # Groq Whisper: ~1s per minute of audio + upload; SpeechKit fallback
        # (no GROQ_API_KEY) is slower, ~3s per minute.
        # Gemini (Kyrgyz): two passes under a ~6.5 min-of-audio-per-minute limit
        if lang == "ky":
            per_minute = 20
        else:
            per_minute = 1 if os.getenv("GROQ_API_KEY") else 3
        est_seconds = int(duration / 60 * per_minute + 5)
        if est_seconds < 10:
            est_str = "несколько секунд"
        else:
            est_str = f"~{seconds_to_human(est_seconds)}"
        await message.reply_text(
            f"Длительность: {duration_str}\n"
            f"Транскрибирую, это займёт {est_str}..."
        )
    except Exception:
        await message.reply_text("Транскрибирую...")

    try:
        # Run in a thread so other users' messages are not blocked
        text = await asyncio.to_thread(
            transcribe, media_path, lang=lang, api_key=YANDEX_API_KEY, verbose=False
        )
    except GeminiQuotaError:
        logger.warning("Gemini daily quota exhausted")
        await message.reply_text(
            "Дневной лимит распознавания кыргызского исчерпан, он обновится завтра. "
            "Можно попробовать /auto, но кыргызская речь там распознаётся плохо."
        )
        return
    except Exception as e:
        logger.exception("Transcription error: %s", e)
        await message.reply_text(
            "Не удалось обработать файл. "
            "Убедитесь что он не повреждён и попробуйте ещё раз."
        )
        return

    if not text.strip():
        await message.reply_text("Не удалось распознать речь в этом файле.")
        return

    # Send as file if text is long, otherwise as message
    if len(text) > TEXT_AS_FILE_CHARS:
        if title:
            text = f"{title}\n\n{text}"
        file_bytes = io.BytesIO(text.encode("utf-8"))
        file_bytes.name = "transcription.txt"
        await message.reply_document(
            document=file_bytes,
            filename="transcription.txt",
            caption=f"Транскрипция готова ({len(text)} символов)"
        )
    else:
        await message.reply_text(text)


async def handle_media(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.message

    if message.voice:
        tg_file_obj, ext = message.voice, ".ogg"
    elif message.video_note:
        tg_file_obj, ext = message.video_note, ".mp4"
    elif message.audio or message.video or message.document:
        tg_file_obj = message.audio or message.video or message.document
        name = getattr(tg_file_obj, "file_name", None) or ""
        ext = os.path.splitext(name)[1] or (".mp4" if message.video else ".mp3")
    else:
        return

    # Check file size
    file_size = tg_file_obj.file_size
    if file_size and file_size > MAX_FILE_MB * 1024 * 1024:
        size_mb = file_size / 1024 / 1024
        await message.reply_text(
            f"Файл слишком большой ({size_mb:.1f} МБ). Максимум — {MAX_FILE_MB} МБ.\n\n"
            "Что можно сделать:\n"
            "1. Если это видео из интернета — отправьте ссылку на него\n"
            "2. Разбейте запись на части по 15-20 минут\n"
            "3. Для голосовых на iPhone: запись → поделиться → сохранить через голосовые сообщения"
        )
        return

    with tempfile.TemporaryDirectory() as tmp:
        media_path = os.path.join(tmp, f"media{ext}")
        tg_file = await tg_file_obj.get_file()
        await tg_file.download_to_drive(media_path)
        await transcribe_and_reply(message, media_path, context.chat_data.get("lang", "auto"))


async def handle_link(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.message
    match = URL_RE.search(message.text or "")
    if not match:
        return
    url = match.group(0)

    status = await message.reply_text("Скачиваю видео...")
    with tempfile.TemporaryDirectory() as tmp:
        try:
            media_path, title = await asyncio.to_thread(download_audio, url, tmp)
        except DownloadError as e:
            await status.edit_text(str(e))
            return
        except Exception as e:
            logger.exception("Download error for %s: %s", url, e)
            await status.edit_text(
                "Не удалось скачать видео по ссылке. "
                "Проверьте, что ссылка открывается, или скачайте видео и отправьте его файлом."
            )
            return
        await status.delete()
        await transcribe_and_reply(message, media_path,
                                   context.chat_data.get("lang", "auto"), title)


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Отправьте голосовое, аудио, видео или ссылку на видео — я переведу речь в текст."
    )


def main() -> None:
    if not TELEGRAM_TOKEN:
        raise RuntimeError("TELEGRAM_BOT_TOKEN not set in .env")
    if not YANDEX_API_KEY:
        raise RuntimeError("YANDEX_API_KEY not set in .env")

    app = ApplicationBuilder().token(TELEGRAM_TOKEN).concurrent_updates(True).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(CommandHandler("ky", cmd_ky))
    app.add_handler(CommandHandler("auto", cmd_auto))
    media_filter = (
        filters.VOICE | filters.AUDIO | filters.VIDEO | filters.VIDEO_NOTE
        | filters.Document.AUDIO | filters.Document.VIDEO
    )
    app.add_handler(MessageHandler(media_filter, handle_media))
    app.add_handler(MessageHandler(filters.TEXT & filters.Regex(URL_RE), handle_link))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))

    logger.info("Bot started")
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
