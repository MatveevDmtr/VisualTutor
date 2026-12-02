import time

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


def test_voice_tail_cue_waits_for_audio_and_holds_the_board_revision(tmp_path):
    class Graph:
        async def astream(self, *_args, context, **_kwargs):
            yield {"type": "delta", "text": "A" * 320 + " "}
            context.board = context.apply(
                BoardAction.model_validate({"op": "add", "elements": [{"id": "a", "kind": "text"}]})
            )
            yield {"type": "tool", "name": "board"}

    class Voice:
        def describe(self):
            return {"input": False, "voices": ["ru"]}

        def synthesize(self, *_args):
            time.sleep(0.1)
            return pcm_wav(bytes(640))

    app = create_app(Settings(data_dir=tmp_path))
    with TestClient(app) as client:
        app.state.graph = Graph()
        app.state.voice = Voice()
        sid = client.post("/api/sessions", json={"title": "Audio cues"}).json()["id"]
        path = f"/api/sessions/{sid}"
        with client.websocket_connect(path + "/live") as ws:
            ws.send_json({"type": "turn", "text": "Create a note", "voice": "ru", "request_id": "test-turn"})
            events = []
            while (event := ws.receive_json())["type"] != "done":
                events.append(event)
                assert event["type"] != "error", event
            assert [event["type"] for event in events][-2:] == ["audio", "cue"]
            assert all(event["turn"] == "test-turn" for event in events)
            assert app.state.store.board(sid).revision == 0
            assert client.patch(path + "/board", json={"op": "clear"}).status_code == 409
            ws.send_json({"type": "cue_played", "cue": events[-1]["cues"][0]})
            assert ws.receive_json()["board"]["revision"] == 1
            assert client.patch(path + "/board", json={"op": "clear"}).status_code == 200
