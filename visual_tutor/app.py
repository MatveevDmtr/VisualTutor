import asyncio
import base64
import json
import logging
import sqlite3
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit
from uuid import uuid4
from wave import Error as WaveError

import httpx
from fastapi import FastAPI, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langsmith import tracing_context
from pydantic import BaseModel, Field, ValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.staticfiles import StaticFiles

from .agent import Assessment, TurnContext, build_graph
from .board import BoardAction, BoardError
from .config import Settings
from .documents import MAX_DOCUMENT_BYTES, extract
from .embedding import Embeddings
from .llm import LlamaClient
from .narration import narrate
from .store import Store
from .voice import (
    MAX_PCM,
    NARRATION_RATE,
    Voice,
    encode_wav,
    narration_pcm,
    select_voice,
    split_spoken_phrases,
)

LOG = logging.getLogger(__name__)


class Title(BaseModel):
    title: str = Field(min_length=1, max_length=120)


class Turn(BaseModel):
    text: str = Field(default="", max_length=12000)
    mode: Literal["chat", "lesson", "article", "demo", "quiz"] = "chat"
    thinking: bool = False
    voice: str | None = Field(default=None, max_length=40)
    language: Literal["ru", "en"] | None = None
    request_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")


def origin_allowed(origin: str | None, host: str | None) -> bool:
    if origin is None:
        return True
    url = urlsplit(origin)
    return url.scheme in ("http", "https") and url.netloc == host


def graph_config(session: str) -> dict:
    return {"configurable": {"thread_id": session}, "recursion_limit": 12}


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        store = Store(cfg.data_dir / "tutor.sqlite3")
        voices = {k: p for k, p in {"ru": cfg.tts_ru, "en": cfg.tts_en}.items() if p}
        app.state.voice = Voice(cfg.stt_model, voices, cfg.stt_device, silero_url=cfg.silero_url)
        app.state.store = store
        app.state.embeddings = Embeddings(cfg.embedding_model) if cfg.embedding_model else None
        app.state.active = {}
        timeout = httpx.Timeout(connect=5, read=90, write=10, pool=5)
        async with (
            httpx.AsyncClient(trust_env=False, timeout=timeout) as http,
            AsyncSqliteSaver.from_conn_string(str(cfg.data_dir / "checkpoints.sqlite3")) as saver,
        ):
            await saver.setup()
            app.state.saver = saver
            app.state.graph = build_graph(saver)
            app.state.model = LlamaClient(http, cfg.llama_url, cfg.model, cfg.api_key)
            yield

    app = FastAPI(title="Visual Tutor", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "[::1]", "testserver"])

    @app.middleware("http")
    async def local_origin(request: Request, call_next):
        if request.method not in ("GET", "HEAD", "OPTIONS") and not origin_allowed(
            request.headers.get("origin"),
            request.headers.get("host"),
        ):
            return JSONResponse({"detail": "Cross-origin writes are not allowed"}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.exception_handler(KeyError)
    async def missing_resource(_request, _exc):
        return JSONResponse({"detail": "Session or item not found"}, status_code=404)

    @app.get("/api/health")
    async def health():
        return {"ok": True, "model": cfg.model, **app.state.voice.describe()}

    @app.get("/api/model")
    async def model_status():
        try:
            models = await app.state.model.models()
        except (httpx.HTTPError, ValueError, KeyError):
            raise HTTPException(503, "Local model endpoint is unavailable") from None
        if cfg.model not in models:
            raise HTTPException(503, "Configured model is unavailable on the local endpoint")
        return {"model": cfg.model}

    @app.get("/api/sessions")
    async def sessions():
        return app.state.store.sessions()

    @app.post("/api/sessions", status_code=201)
    async def create(data: Title):
        return app.state.store.create(data.title.strip() or "Новый урок")

    @app.get("/api/sessions/{sid}")
    async def session_detail(sid: str):
        store = app.state.store
        board = store.board(sid)
        snapshot = await app.state.graph.aget_state(graph_config(sid))
        return {
            "board": board.model_dump(),
            "messages": [message for message in snapshot.values.get("history", []) if not message.get("spoken_only")],
            "documents": store.documents(sid),
            "knowledge": store.knowledge(sid),
        }

    @app.patch("/api/sessions/{sid}", status_code=204)
    async def rename(sid: str, data: Title):
        app.state.store.rename(sid, data.title.strip() or "Урок")
        return Response(status_code=204)

    @app.delete("/api/sessions/{sid}", status_code=204)
    async def delete(sid: str):
        if sid in app.state.active:
            raise HTTPException(409, "Stop the current turn first")
        app.state.store.board(sid)
        app.state.active[sid] = object()
        try:
            await app.state.saver.adelete_thread(sid)
            app.state.store.delete(sid)
        finally:
            app.state.active.pop(sid)
        return Response(status_code=204)

    @app.get("/api/sessions/{sid}/board/{page}")
    async def board_page(sid: str, page: int):
        return app.state.store.board(sid, page)

    @app.patch("/api/sessions/{sid}/board")
    async def board_update(sid: str, action: BoardAction):
        if sid in app.state.active:
            raise HTTPException(409, "Wait for the current turn to finish")
        try:
            return app.state.store.board_action(sid, action, uuid4().hex)
        except (BoardError, ValidationError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/sessions/{sid}/documents", status_code=201)
    async def upload(sid: str, request: Request, name: str = Query(min_length=1, max_length=160)):
        app.state.store.board(sid)
        data = bytearray()
        async for chunk in request.stream():
            data.extend(chunk)
            if len(data) > MAX_DOCUMENT_BYTES:
                raise HTTPException(413, "Document exceeds 10 MiB")
        title = Path(name.replace("\\", "/")).name
        try:
            passages = await asyncio.to_thread(extract, title, bytes(data))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        try:
            vectors = None
            if app.state.embeddings:
                try:
                    vectors = await asyncio.to_thread(
                        app.state.embeddings.encode, [text for text, _ in passages]
                    )
                except (OSError, RuntimeError, ValueError, ImportError) as exc:
                    LOG.warning("Local embedding cannot process document (%s)", type(exc).__name__)
                    raise HTTPException(503, "Local embedding model is unavailable") from None
            document = app.state.store.add_document(sid, title, passages, vectors=vectors)
        except sqlite3.IntegrityError:
            raise HTTPException(404, "Session not found") from None
        return {"id": document, "title": title, "chunks": len(passages)}

    @app.delete("/api/sessions/{sid}/documents/{doc}", status_code=204)
    async def remove_document(sid: str, doc: str):
        app.state.store.delete_document(sid, doc)
        return Response(status_code=204)

    @app.put("/api/sessions/{sid}/knowledge", status_code=204)
    async def edit_knowledge(sid: str, item: Assessment):
        app.state.store.board(sid)
        app.state.store.assess(sid, **item.model_dump())
        return Response(status_code=204)

    @app.delete("/api/sessions/{sid}/knowledge", status_code=204)
    async def remove_knowledge(sid: str, concept: str = Query(min_length=1, max_length=150)):
        app.state.store.remove_knowledge(sid, concept)
        return Response(status_code=204)

    @app.websocket("/api/sessions/{sid}/live")
    async def live(ws: WebSocket, sid: str):
        if not origin_allowed(ws.headers.get("origin"), ws.headers.get("host")):
            await ws.close(code=1008)
            return
        store = app.state.store
        try:
            store.board(sid)
        except KeyError:
            await ws.close(code=1008)
            return
        await ws.accept()
        task = None
        pcm = bytearray()
        recording = False
        owner = object()

        async def send(event: dict):
            await ws.send_json(event)

        def release():
            if app.state.active.get(sid) is owner:
                app.state.active.pop(sid)

        async def stop():
            nonlocal task
            if task:
                if not task.done():
                    task.cancel()
                with suppress(asyncio.CancelledError, WebSocketDisconnect, RuntimeError):
                    await task
            task = None
            release()

        async def run(request: Turn, audio: bytes | None):
            turn_id, now = request.request_id or uuid4().hex, time.monotonic()
            voice = app.state.voice
            voice_name = None
            first_delta = None
            first_audio = None
            voice_only = False
            speech_tail = ""
            text = request.text.strip()
            recognizing = audio is not None

            async def render_phrase(phrase: str) -> bytes:
                for _ in range(2):
                    try:
                        wav = await asyncio.to_thread(voice.synthesize, phrase, voice_name)
                        return narration_pcm(wav)
                    except (ValueError, RuntimeError, ImportError, OSError, EOFError, WaveError) as exc:
                        error = exc
                LOG.warning("Local TTS failed (%s)", type(error).__name__)
                message = "Не удалось озвучить один из фрагментов."
                if not voice_only:
                    message += " Текст доступен в диалоге."
                await send({"type": "voice_error", "turn": turn_id, "message": message})
                return b""

            async def send_audio(pcm: bytes | bytearray, cues: list[dict]):
                nonlocal first_audio
                if first_audio is None:
                    first_audio = time.monotonic() - now
                await send({
                    "type": "audio", "turn": turn_id,
                    "wav": base64.b64encode(encode_wav(pcm, NARRATION_RATE)).decode("ascii"),
                    "duration_ms": round(len(pcm) * 500 / NARRATION_RATE),
                    "cues": cues,
                })

            async def play_phrase(phrase: str):
                if not phrase.strip():
                    return
                fragment = await render_phrase(phrase)
                if fragment:
                    lead_in = bytes(2 * NARRATION_RATE * 450 // 1000) if first_audio is None else b""
                    await send_audio(lead_in + fragment, [])

            async def play_narration(narration: list[tuple[str, str | None]]):
                # Leave the output device time to start before the first syllable.
                pcm = bytearray(2 * NARRATION_RATE * 450 // 1000)
                pause = bytes(2 * NARRATION_RATE * 140 // 1000)
                cues = []
                for phrase, focus in narration:
                    fragment = await render_phrase(phrase)
                    if not fragment:
                        continue
                    if cues:
                        pcm.extend(pause)
                    cues.append({"start_ms": round(len(pcm) * 500 / NARRATION_RATE), "focus": focus})
                    pcm.extend(fragment)
                if cues:
                    pcm.extend(bytes(2 * NARRATION_RATE * 400 // 1000))
                    await send_audio(pcm, cues)

            def apply(action):
                return store.board_action(sid, action, uuid4().hex)

            try:
                await send(
                    {
                        "type": "status",
                        "turn": turn_id,
                        "text": "Распознаю речь" if audio else "Готовлю ответ",
                    }
                )
                if audio is not None:
                    text = await asyncio.to_thread(voice.transcribe, audio, request.language)
                if not text:
                    message = (
                        "Речь не распознана. Проверьте микрофон и повторите."
                        if recognizing
                        else "Введите вопрос."
                    )
                    await send({"type": "error", "turn": turn_id, "message": message})
                    return
                recognizing = False
                voice_name = select_voice(request.voice, text, voice.describe()["voices"])
                initial_board = store.board(sid)
                ctx = TurnContext(sid, app.state.model, store, initial_board, apply, app.state.embeddings)
                config = graph_config(sid)
                with tracing_context(enabled=False):
                    async with asyncio.timeout(270):
                        async for event in app.state.graph.astream(
                            {"text": text, "mode": request.mode, "thinking": request.thinking,
                             "voice_language": voice_name},
                            config,
                            context=ctx,
                            stream_mode="custom",
                            durability="sync",
                        ):
                            kind = event["type"]
                            if kind == "speech_delta":
                                phrases, speech_tail = split_spoken_phrases(speech_tail + event["text"])
                                for phrase in phrases:
                                    await play_phrase(phrase)
                                continue
                            if kind == "user":
                                voice_only = event["voice_only"]
                            if kind == "delta" and first_delta is None:
                                first_delta = time.monotonic() - now
                            await send(event | {"turn": turn_id})
                    if voice_only:
                        await play_phrase(speech_tail)
                    elif voice_name:
                        await send({"type": "status", "turn": turn_id, "text": "Готовлю устное объяснение"})
                        snapshot = await app.state.graph.aget_state(config)
                        answer = snapshot.values["history"][-1]["content"]
                        try:
                            async with asyncio.timeout(100):
                                narration = await narrate(ctx.model, text, answer, voice_name, initial_board, ctx.board)
                        except (httpx.HTTPError, TimeoutError, ValueError) as exc:
                            LOG.warning("Local narration failed (%s)", type(exc).__name__)
                            await send({
                                "type": "voice_error",
                                "turn": turn_id,
                                "message": "Не удалось подготовить устное объяснение. Ответ доступен в диалоге.",
                            })
                        else:
                            await play_narration(narration)
                await send(
                    {
                        "type": "done",
                        "turn": turn_id,
                        "metrics": {
                            "total_s": round(time.monotonic() - now, 3),
                            "first_text_s": first_delta,
                            "first_audio_s": first_audio,
                        },
                    }
                )
            except (WebSocketDisconnect, asyncio.CancelledError):
                raise
            except (
                httpx.HTTPError,
                TimeoutError,
                ValueError,
                TypeError,
                ImportError,
                OSError,
                RuntimeError,
            ) as exc:
                if recognizing:
                    message = "Не удалось распознать речь. Проверьте микрофон и повторите."
                elif isinstance(exc, (TimeoutError, httpx.TimeoutException)):
                    message = "Локальная модель не успела ответить. Попробуйте сократить запрос."
                elif isinstance(exc, httpx.HTTPStatusError):
                    LOG.warning("Model returned HTTP %s", exc.response.status_code)
                    message = "Локальная модель отклонила запрос. Повторите реплику."
                elif isinstance(exc, httpx.HTTPError):
                    message = "Соединение с локальной моделью прервалось. Повторите реплику."
                else:
                    message = "Локальная модель не завершила ответ. Повторите запрос или сократите его."
                LOG.warning("Tutor turn failed (%s)", type(exc).__name__)
                await send(
                    {
                        "type": "error",
                        "turn": turn_id,
                        "message": message,
                    }
                )
            finally:
                release()

        try:
            while True:
                message = await ws.receive()
                if message["type"] == "websocket.disconnect":
                    break
                binary = message.get("bytes")
                if binary is not None:
                    if recording and len(pcm) + len(binary) <= MAX_PCM:
                        pcm.extend(binary)
                    elif recording:
                        pcm.clear()
                        recording = False
                        await send({"type": "error", "message": "Запись превышает 90 секунд"})
                    continue
                if len(message.get("text") or "") > 32_000:
                    await send({"type": "error", "message": "Сообщение слишком длинное"})
                    continue
                try:
                    event = json.loads(message.get("text") or "")
                    kind = event.get("type")
                    if kind == "cancel":
                        await stop()
                        recording = False
                        pcm.clear()
                        await send({"type": "cancelled"})
                    elif kind == "audio_start":
                        await stop()
                        recording = True
                        pcm.clear()
                    elif kind in ("turn", "audio_end"):
                        if sid in app.state.active or (task and not task.done()):
                            await send({"type": "error", "message": "Реплика уже выполняется"})
                            continue
                        data = Turn.model_validate(event)
                        if kind == "audio_end":
                            if not recording:
                                continue
                            audio = bytes(pcm)
                            pcm.clear()
                            recording = False
                        else:
                            audio = None
                        app.state.active[sid] = owner
                        task = asyncio.create_task(run(data, audio))
                except (TypeError, ValueError, AttributeError, KeyError):
                    await send({"type": "error", "message": "Некорректная команда сессии"})
        except WebSocketDisconnect:
            pass
        finally:
            await stop()

    if cfg.frontend_dir.is_dir():
        assets = cfg.frontend_dir / "assets"
        if assets.is_dir():
            app.mount("/assets", StaticFiles(directory=assets), name="assets")

        @app.get("/", include_in_schema=False)
        async def frontend():
            return FileResponse(cfg.frontend_dir / "index.html")

        @app.get("/capture.js", include_in_schema=False)
        async def worklet():
            return FileResponse(cfg.frontend_dir / "capture.js", media_type="text/javascript")

    return app


app = create_app()
