"""Проверка содержимого в ffmpeg. В запрос передаются исходные байты."""

import asyncio
import os
from contextlib import suppress

from .costs import Unavailable

MAX_INPUT = 20_000_000
MAX_SECONDS = 1200


def image_type(data: bytes) -> str | None:
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "webp"
    return None


def sound_type(data: bytes) -> str:
    if data.startswith(b"OggS") and (b"OpusHead" in data[:128] or b"vorbis" in data[:128]):
        return "ogg"
    if data.startswith(b"RIFF") and data[8:12] == b"WAVE":
        return "wav"
    if data.startswith(b"fLaC"):
        return "flac"
    if data.startswith(b"ID3") or data[:1] == b"\xff" and data[1:2] >= b"\xe0":
        return "mp3"
    raise Unavailable("Не узнал запись. Поддерживаются OGG/Opus, WAV, FLAC и MP3.")


async def decode(data: bytes, kind: str, *args: str) -> bytes:
    try:
        process = await asyncio.create_subprocess_exec(
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-protocol_whitelist",
            "pipe",
            "-format_whitelist",
            kind,
            "-max_pixels",
            "48000000",
            "-threads",
            "1",
            "-i",
            "pipe:0",
            *args,
            "pipe:1",
            env={"PATH": os.environ.get("PATH", os.defpath)},
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
    except OSError:
        raise Unavailable("Для проверки фото и голоса установите ffmpeg.") from None
    try:
        async with asyncio.timeout(30):
            output, _ = await process.communicate(data)
    except TimeoutError:
        raise Unavailable("Проверка вложения заняла слишком долго.") from None
    finally:
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.kill()
            await process.communicate()
    if process.returncode or not output:
        raise Unavailable("Вложение повреждено или формат не поддерживается.")
    return output


async def inspect_media(data: bytes, kind: str) -> tuple[str, float | None]:
    if not data or len(data) > MAX_INPUT:
        raise Unavailable("Нужен непустой файл до 20 МБ.")
    if ext := image_type(data):
        if kind in ("voice", "audio"):
            raise Unavailable("Вместо аудиозаписи получено изображение.")
        await decode(
            data,
            ext + "_pipe",
            "-an",
            "-frames:v",
            "1",
            "-vf",
            "scale=1:1",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
        )
        return "image/" + ext, None
    if kind == "photo":
        raise Unavailable("Фото должно быть в JPEG, PNG или WebP.")
    if kind == "document":
        return (
            "application/pdf" if data.startswith(b"%PDF-") else "application/octet-stream"
        ), None
    ext = sound_type(data)
    # Длительность в метаданных пропускает, например, второй поток в составном Ogg.
    pcm = await decode(
        data, ext, "-vn", "-t", str(MAX_SECONDS + 1), "-ac", "1", "-ar", "16000", "-f", "s16le"
    )
    seconds = len(pcm) / 32000
    if seconds > MAX_SECONDS:
        raise Unavailable("Запись длиннее 20 минут. Пришлите её частями.")
    return ("audio/mpeg" if ext == "mp3" else "audio/" + ext), seconds
