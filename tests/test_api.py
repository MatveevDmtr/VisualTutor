import base64
import json
import wave
from asyncio import Event as AsyncEvent
from asyncio import to_thread
from io import BytesIO
from threading import Event

from fastapi.testclient import TestClient

from visual_tutor.app import create_app, graph_config
from visual_tutor.config import Settings
from visual_tutor.voice import pcm_wav


def test_session_document_and_origin(tmp_path):
    app = create_app(Settings(data_dir=tmp_path))
    with TestClient(app) as client:
        assert client.get("/api/health").json()["ok"]
        assert (
            client.post(
                "/api/sessions", json={"title": "Bad"}, headers={"Origin": "https://example.org"}
            ).status_code
            == 403
        )
        sid = client.post("/api/sessions", json={"title": "ML"}).json()["id"]
        response = client.post(
            f"/api/sessions/{sid}/documents",
            params={"name": "lesson.txt"},
            content="Градиентный спуск.".encode(),
            headers={"Content-Type": "application/octet-stream"},
        )
        assert response.status_code == 201
        assert client.get(f"/api/sessions/{sid}").json()["documents"][0]["title"] == "lesson.txt"
        assert client.delete(f"/api/sessions/{sid}").status_code == 204
        assert client.get(f"/api/sessions/{sid}").status_code == 404


def test_board_first_lesson_transcribes_the_exact_spoken_segments(tmp_path):
    introduction = "Внимание помогает токену собрать контекст из других токенов."
    inputs = "На входе матрица $X_t$, по одной строке на токен."
    quantities = "Матрицы проекций обучаются, а запросы и ключи вычисляются для каждого входа."
    phrases = [
        "Нормировка нужна, чтобы сравнивать оценки в одном масштабе.",
        "В первом пункте видно, что скалярное произведение даёт оценку.",
        "Смотрим на блок нормировки.",
    ]

    class LessonModel:
        async def complete(self, messages, tools, on_text, *, response_schema=None, **kwargs):
            fields = (response_schema or {}).get("properties", {})
            if "points" in fields:
                if fields["diagram"].get("$ref") != "#/$defs/Diagram":
                    raise ValueError("An explicit diagram request must require a diagram in the model schema")
                return {"content": json.dumps({
                    "title": "Оценки внимания", "page_mode": "new",
                    "points": [{"text": "Сравниваем запрос и ключ", "latex": "QK^T"}],
                    "diagram": {"nodes": [
                        {"label": "Оценки", "column": 0, "latex": "S"},
                        {"label": "Нормировка", "column": 1, "latex": ""},
                    ], "edges": [{"source": 0, "target": 1, "latex": ""}], "notes": [], "sections": []},
                })}
            if "segments" not in fields:
                raise ValueError("A board lesson must not generate a separate prose answer")
            data = json.loads(messages[-1]["content"])
            point = next(item for item in data["board"] if item.get("number") == 1)
            block = next(item for item in data["board"] if item["label"] == "Нормировка")
            assert block.get("number") is None
            return {"content": json.dumps({
                "introduction": introduction,
                "inputs": {"text": inputs, "focus": point["ref"]},
                "quantities": {"text": quantities, "focus": ""},
                "segments": [
                    {"text": phrases[0], "focus": ""},
                    {"text": phrases[1], "focus": point["ref"]},
                    {"text": phrases[2], "focus": block["ref"]},
                ],
            })}

    app = create_app(Settings(data_dir=tmp_path))
    with TestClient(app) as client:
        app.state.model = LessonModel()
        app.state.voice = StubVoice()
        sid = client.post("/api/sessions", json={"title": "Board first"}).json()["id"]
        path = f"/api/sessions/{sid}"
        with client.websocket_connect(path + "/live") as ws:
            ws.send_json({"type": "turn", "text": "Нарисуй схему внимания", "voice": "auto", "languages": ["ru"]})
            events = []
            while (event := ws.receive_json())["type"] != "done":
                assert event["type"] not in {"error", "board_error", "voice_error"}, event
                events.append(event)
        assert next(event for event in events if event["type"] == "user")["transcript"] is True
        kinds = [event["type"] for event in events]
        assert kinds.index("board") < kinds.index("delta") < kinds.index("audio")
        spoken = [introduction, inputs, quantities, *phrases]
        assert "".join(event["text"] for event in events if event["type"] == "delta") == "\n\n".join(spoken)
        audio = next(event for event in events if event["type"] == "audio")
        snapshot = client.get(path).json()
        board = snapshot["board"]["elements"]
        assert [board[cue["focus"]]["label"] if cue["focus"] else None for cue in audio["cues"]] == [
            None, "Сравниваем запрос и ключ", None, None, "Сравниваем запрос и ключ", "Нормировка",
        ]
        assert snapshot["messages"][-1]["content"] == "\n\n".join(spoken)
        assert app.state.voice.synthesized == spoken


def test_native_board_narration_uses_tool_result_and_valid_targets(tmp_path):
    app = create_app(Settings(data_dir=tmp_path))
    with TestClient(app) as client:
        voice = StubVoice()
        model = StubModel([
            {"text": "Запрос похож на вопрос к библиотекарю.", "focus": "A"},
            {"text": "Вес показывает пользу найденного материала.", "focus": "unknown"},
        ], draw=True)
        app.state.model = model
        app.state.voice = voice
        sid = client.post("/api/sessions", json={"title": "Audio and board"}).json()["id"]
        with client.websocket_connect(f"/api/sessions/{sid}/live") as ws:
            ws.send_json({"type": "turn", "text": "Добавь на доску прямоугольник", "voice": "ru"})
            events = []
            while (event := ws.receive_json())["type"] != "done":
                events.append(event)
                assert event["type"] != "error", event
            kinds = [event["type"] for event in events]
            assert "board" in kinds and kinds.index("board") < kinds.index("audio")
            assert max(i for i, kind in enumerate(kinds) if kind == "delta") < kinds.index("audio")
            audio = [event for event in events if event["type"] == "audio"]
            assert len(audio) == 1
            assert audio[0]["cues"] == [{"start_ms": 450, "focus": "note"}, {"start_ms": 610, "focus": None}]
            assert voice.synthesized == [segment["text"] for segment in model.segments]
            assert model.narration_input["notes"] == model.spoken_answer
            assert app.state.store.board(sid).revision == 1
            ws.send_json({"type": "cancel"})
            assert ws.receive_json()["type"] == "cancelled"
        snapshot = client.get(f"/api/sessions/{sid}").json()
        assert snapshot["board"]["elements"]["note"]["highlighted"] is False
        assert snapshot["messages"][-1]["content"] == "\n\n".join(voice.synthesized)
        # Playback must work from a fresh connection without using the model.
        app.state.model = None
        with client.websocket_connect(f"/api/sessions/{sid}/live") as ws:
            ws.send_json({"type": "replay", "request_id": "stale", "message_index": 1, "content": "Другой ответ."})
            assert ws.receive_json() == {
                "type": "error", "turn": "stale", "replay": True,
                "message": "Транскрипт больше недоступен. Обновите урок.",
            }
            ws.send_json({
                "type": "replay", "request_id": "repeat", "message_index": 1,
                "content": snapshot["messages"][-1]["content"],
            })
            assert ws.receive_json()["type"] == "status"
            replay = ws.receive_json()
            assert replay == audio[0] | {"turn": "repeat"}
            assert ws.receive_json()["type"] == "done"
        assert voice.synthesized == [segment["text"] for segment in model.segments] * 2
        assert client.get(f"/api/sessions/{sid}").json() == snapshot


class StubVoice:
    def __init__(self):
        self.synthesized = []

    def describe(self):
        return {"input": False, "voices": ["ru"]}

    def synthesize(self, text, _name):
        self.synthesized.append(text)
        return pcm_wav(b"\x34\x08" * 320)


def test_replay_of_legacy_transcript_uses_the_saved_text(tmp_path):
    app = create_app(Settings(data_dir=tmp_path))
    with TestClient(app) as client:
        app.state.model = None
        voice = StubVoice()
        app.state.voice = voice
        sid = client.post("/api/sessions", json={"title": "Saved lesson"}).json()["id"]
        transcript = "Кью обозначает запрос. Кэй обозначает ключ."
        history = [
            {"role": "assistant", "content": "Старая служебная запись", "spoken_only": True},
            {"role": "user", "content": "Как читать обозначения?"},
            {"role": "assistant", "content": transcript, "transcript": True},
        ]
        client.portal.call(app.state.graph.aupdate_state, graph_config(sid), {"history": history}, "speak")
        path = f"/api/sessions/{sid}"
        snapshot = client.get(path).json()
        with client.websocket_connect(path + "/live") as ws:
            ws.send_json({"type": "replay", "message_index": 1, "content": transcript})
            assert ws.receive_json()["type"] == "status"
            while (event := ws.receive_json())["type"] == "audio":
                assert event["wav"]
            assert event["type"] == "done"
        assert " ".join(voice.synthesized) == transcript
        assert client.get(path).json() == snapshot


class StubModel:
    spoken_answer = "Веса задают вклад каждого значения."

    def __init__(self, segments=None, *, draw=False):
        self.segments = segments
        self.draw = draw
        self.narration_input = None

    async def complete(
        self, messages, tools, on_text, *, response_schema=None, thinking=False, max_tokens=None, require_tool=False,
    ):
        if response_schema:
            fields = response_schema["properties"]
            if "format" in fields:
                return {"role": "assistant", "content": '{"format":"lesson"}'}
            if "points" in fields:
                return {"role": "assistant", "content": json.dumps({
                    "title": "Веса", "page_mode": "new", "diagram": None,
                    "points": [{"text": "Вклад значений", "latex": "w_i v_i"}],
                })}
            self.narration_input = json.loads(messages[-1]["content"])
            if self.segments is None:
                raise ValueError("malformed narration")
            context = {"introduction": "", "inputs": None, "quantities": None} if "inputs" in fields else {}
            return {"role": "assistant", "content": json.dumps(context | {"segments": self.segments})}
        if self.draw and not any(item["role"] == "tool" for item in messages):
            return {
                "role": "assistant", "content": "", "tool_calls": [{
                    "type": "function", "id": "board-call",
                    "function": {"name": "board", "arguments": json.dumps({"op": "add", "elements": [
                        {"id": "note", "kind": "rectangle", "label": "Запрос"},
                    ]})},
                }],
            }
        on_text(self.spoken_answer[:23])
        on_text(self.spoken_answer[23:])
        return {"role": "assistant", "content": self.spoken_answer}


def test_entire_narration_is_delivered_without_playback_acknowledgements(tmp_path):
    class FlakyVoice(StubVoice):
        def synthesize(self, text, name):
            wav = super().synthesize(text, name)
            return b"broken" if len(self.synthesized) == 3 else wav

    segments = [{"text": f"Следующая фраза номер {i}.", "focus": ""} for i in range(12)]
    app = create_app(Settings(data_dir=tmp_path))
    with TestClient(app) as client:
        voice = FlakyVoice()
        app.state.model = StubModel(segments)
        app.state.voice = voice
        sid = client.post("/api/sessions", json={"title": "Long audio"}).json()["id"]
        with client.websocket_connect(f"/api/sessions/{sid}/live") as ws:
            ws.send_json({"type": "turn", "text": "Длинный ответ", "voice": "ru", "audio_flow": True})
            clips = []
            while True:
                event = ws.receive_json()
                assert event["type"] != "error", event
                if event["type"] == "audio":
                    clips.append(event)
                    assert "cues" in event
                if event["type"] == "done":
                    break
            assert len(clips) == 1
            assert [cue["start_ms"] for cue in clips[0]["cues"]] == list(range(450, 2211, 160))
            assert clips[0]["duration_ms"] == 2630
            with wave.open(BytesIO(base64.b64decode(clips[0]["wav"]))) as track:
                assert track.getframerate() == 24000
                track.setpos(10800)
                assert track.readframes(1) == b"\x34\x08"
                track.setpos(24 * 2210)
                assert track.readframes(1) == b"\x34\x08"
                track.setpos(0)
                assert track.readframes(10800) == bytes(21600)
                track.setpos(track.getnframes() - 9600)
                assert track.readframes(9600) == bytes(19200)
            assert voice.synthesized[2] == voice.synthesized[3]
            assert voice.synthesized[-1] == segments[-1]["text"]
            assert len(voice.synthesized) == 13


def test_board_survives_narration_failure_and_muted_turn_keeps_transcript(tmp_path):
    app = create_app(Settings(data_dir=tmp_path))
    with TestClient(app) as client:
        model = StubModel()
        voice = StubVoice()
        app.state.model = model
        app.state.voice = voice
        sid = client.post("/api/sessions", json={"title": "Narration failure"}).json()["id"]
        with client.websocket_connect(f"/api/sessions/{sid}/live") as ws:
            ws.send_json({"type": "turn", "text": "Напиши главное о весах."})
            remaining = []
            while (event := ws.receive_json())["type"] != "done":
                assert event["type"] not in {"error", "voice_error"}, event
                remaining.append(event["type"])
            assert "board" in remaining and "delta" in remaining and "audio" not in remaining
        snapshot = client.get(f"/api/sessions/{sid}").json()
        assert snapshot["messages"][-1]["content"] == model.spoken_answer
        assert snapshot["messages"][-1]["transcript"] is True
        assert snapshot["messages"][-1]["board_page"] == 1
        assert voice.synthesized == []


def test_followup_speaks_before_generation_finishes_and_stays_in_model_context(tmp_path):
    first_phrase = "Веса показывают, на какой источник информации смотреть внимательнее."
    second_phrase = "После нормировки их сумма равна единице."
    allow_finish = Event()

    class DialogueModel(StubModel):
        async def complete(self, messages, tools, on_text, **kwargs):
            schema = kwargs.get("response_schema")
            if schema and "format" in schema.get("properties", {}):
                return {"role": "assistant", "content": '{"format":"voice"}'}
            question = messages[-1]["content"]
            if question == "А почему веса важны?":
                assert any(item["content"] == self.spoken_answer for item in messages)
                assert not tools
                on_text(first_phrase + " ")
                assert await to_thread(allow_finish.wait, 5), "speech did not start during generation"
                on_text(second_phrase)
                return {"role": "assistant", "content": f"{first_phrase} {second_phrase}"}
            if question == "Ответь голосом, чему равна сумма.":
                assert any(second_phrase in item["content"] for item in messages[:-1])
            return await super().complete(messages, tools, on_text, **kwargs)

    app = create_app(Settings(data_dir=tmp_path))
    with TestClient(app) as client:
        app.state.model = DialogueModel()
        app.state.voice = StubVoice()
        sid = client.post("/api/sessions", json={"title": "Voice follow-up"}).json()["id"]
        endpoint = f"/api/sessions/{sid}"
        with client.websocket_connect(endpoint + "/live") as ws:
            ws.send_json({"type": "turn", "text": "Напиши, что такое веса."})
            while (event := ws.receive_json())["type"] != "done":
                assert event["type"] != "error", event
            before = client.get(endpoint).json()["board"]
            ws.send_json({"type": "turn", "text": "А почему веса важны?", "voice": "ru"})
            chunks = 0
            while (event := ws.receive_json())["type"] != "done":
                assert event["type"] not in {"error", "voice_error", "board", "speech_delta"}, event
                if event["type"] == "user":
                    assert event["transcript"] is True
                if event["type"] == "audio":
                    chunks += 1
                    allow_finish.set()
            assert chunks == 2
            ws.send_json({"type": "turn", "text": "Ответь голосом, чему равна сумма."})
            while (event := ws.receive_json())["type"] != "done":
                assert event["type"] != "error", event
        snapshot = client.get(endpoint).json()
        assert snapshot["board"] == before
        assert [msg["content"] for msg in snapshot["messages"] if msg["role"] == "assistant"] == [
            DialogueModel.spoken_answer, f"{first_phrase} {second_phrase}", DialogueModel.spoken_answer,
        ]


def test_microphone_interrupts_spoken_generation_and_starts_a_fresh_turn(tmp_path):
    interrupted = Event()
    first_question = "Ответь голосом, зачем нужны веса?"

    class InterruptibleModel(StubModel):
        next_context: list[dict]

        async def complete(self, messages, tools, on_text, **kwargs):
            if messages[-1]["content"] == first_question:
                on_text("Веса помогают выбрать наиболее полезные части входа. ")
                try:
                    await AsyncEvent().wait()
                finally:
                    interrupted.set()
            if kwargs.get("response_schema"):
                return {"content": '{"format":"voice"}'}
            assert "Spoken language: English" in messages[0]["content"]
            self.next_context = messages[:-1]
            return await super().complete(messages, tools, on_text, **kwargs)

    class MicrophoneVoice(StubVoice):
        def recognize(self, _audio, languages):
            assert languages == ("en",)
            return "What do they add up to?", "en"

    app = create_app(Settings(data_dir=tmp_path))
    with TestClient(app) as client:
        app.state.model = InterruptibleModel()
        app.state.voice = MicrophoneVoice()
        sid = client.post("/api/sessions", json={"title": "Interrupt a spoken reply"}).json()["id"]
        with client.websocket_connect(f"/api/sessions/{sid}/live") as ws:
            ws.send_json({"type": "turn", "text": first_question, "voice": "ru",
                          "request_id": "initial"})
            while (event := ws.receive_json())["type"] != "audio":
                assert event["type"] not in {"done", "error"}, event
            ws.send_json({"type": "audio_start"})
            ws.send_bytes(b"\x00\x00" * 320)
            ws.send_json({"type": "audio_end", "request_id": "next", "languages": ["en"]})
            while (event := ws.receive_json())["type"] != "done":
                assert event["type"] != "error" and event.get("turn") == "next", event
            assert event["turn"] == "next" and interrupted.is_set()
        assert any(message["content"] == first_question for message in app.state.model.next_context)
        snapshot = client.get(f"/api/sessions/{sid}").json()
        assert [message["content"] for message in snapshot["messages"] if message["role"] == "user"] == [
            first_question, "What do they add up to?",
        ]
