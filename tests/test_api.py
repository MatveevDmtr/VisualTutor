from fastapi.testclient import TestClient

from visual_tutor.app import create_app
from visual_tutor.board import BoardAction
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


def test_board_is_saved_without_audio_playback_and_survives_cancel(tmp_path):
    class Graph:
        async def astream(self, *_args, context, **_kwargs):
            context.board = context.apply(
                BoardAction.model_validate({"op": "add", "elements": [{"id": "note", "kind": "text"}]})
            )
            yield {"type": "board", "board": context.board.model_dump()}
            yield {"type": "tool", "name": "board", "result": {"revision": context.board.revision}}
            yield {"type": "delta", "text": "Вот схема. Проверьте подписи."}

    app = create_app(Settings(data_dir=tmp_path))
    with TestClient(app) as client:
        app.state.graph = Graph()
        app.state.voice = StubVoice()
        sid = client.post("/api/sessions", json={"title": "Audio and board"}).json()["id"]
        with client.websocket_connect(f"/api/sessions/{sid}/live") as ws:
            ws.send_json({"type": "turn", "text": "Draw a diagram", "voice": "ru", "audio_flow": True})
            events = []
            while (event := ws.receive_json())["type"] != "done":
                events.append(event)
                assert event["type"] != "error", event
            kinds = [event["type"] for event in events]
            assert "board" in kinds and kinds.index("board") < kinds.index("audio")
            assert app.state.store.board(sid).revision == 1
            ws.send_json({"type": "cancel"})
            assert ws.receive_json()["type"] == "cancelled"
        assert "note" in app.state.store.board(sid).elements


class StubVoice:
    synthesized = 0

    def describe(self):
        return {"input": False, "voices": ["ru"]}

    def synthesize(self, *_args):
        self.synthesized += 1
        return pcm_wav(bytes(640))


def test_long_audio_uses_a_bounded_window_and_finishes_after_acknowledgements(tmp_path):
    class Graph:
        async def astream(self, *_args, **_kwargs):
            yield {"type": "delta", "text": "Следующая фраза. " * 25}

    app = create_app(Settings(data_dir=tmp_path))
    with TestClient(app) as client:
        voice = StubVoice()
        app.state.graph = Graph()
        app.state.voice = voice
        sid = client.post("/api/sessions", json={"title": "Long audio"}).json()["id"]
        with client.websocket_connect(f"/api/sessions/{sid}/live") as ws:
            ws.send_json({"type": "turn", "text": "Длинный ответ", "voice": "ru", "audio_flow": True})
            clips = []
            while len(clips) < 2:
                event = ws.receive_json()
                assert event["type"] not in ("error", "done"), event
                if event["type"] == "audio":
                    clips.append(event)
            assert all(clip.get("clip") for clip in clips)
            assert voice.synthesized == 2

            seen = set()
            while clips:
                clip = clips.pop(0)
                assert clip["clip"] not in seen
                seen.add(clip["clip"])
                ws.send_json({"type": "audio_finished", "turn": clip["turn"], "clip": clip["clip"]})
                if len(seen) + len(clips) < 25:
                    event = ws.receive_json()
                    assert event["type"] == "audio", event
                    clips.append(event)
            assert len(seen) == 25
            assert ws.receive_json()["type"] == "done"
