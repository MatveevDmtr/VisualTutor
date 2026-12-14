import json

import httpx
import pytest
from fastapi.testclient import TestClient
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

from visual_tutor.app import create_app
from visual_tutor.config import Settings


@pytest.mark.parametrize("capture_text", [False, True])
def test_turn_exports_nested_spans_without_credentials_or_model_messages(tmp_path, monkeypatch, capture_text):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread

    exports = []

    class Collector(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = self.rfile.read(int(self.headers["Content-Length"]))
            if self.headers.get("Content-Encoding") == "gzip":
                import gzip

                payload = gzip.decompress(payload)
            exports.append((self.path, ExportTraceServiceRequest.FromString(payload)))
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Collector)
    worker = Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        monkeypatch.setenv("LANGFUSE_BASE_URL", f"http://127.0.0.1:{server.server_port}")
        monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", f"pk-lf-local-test-{server.server_port}")
        monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-local-test")
        app = create_app(Settings(
            _env_file=None, data_dir=tmp_path, api_key="private-model-token",
            langfuse_capture_text=capture_text,
        ))

        async def model(request):
            assert request.headers["authorization"] == "Bearer private-model-token"
            payload = json.loads(request.content)
            retrieved = [msg for msg in payload["messages"] if msg["role"] == "tool"]
            assert payload.get("tool_choice") == (None if retrieved else "required")
            if len(retrieved) < 2:
                query = "dataset" if not retrieved else json.loads(retrieved[-1]["content"])[0]["text"].split()[-1]
                call = {"index": 0, "id": f"call-{len(retrieved)}", "function": {
                    "name": "find_material", "arguments": json.dumps({"query": query}),
                }}
                frame = {"choices": [{"delta": {"tool_calls": [call]}}]}
                return httpx.Response(200, text=f"data: {json.dumps(frame)}\n\ndata: [DONE]\n\n")
            assert [msg["tool_call_id"] for msg in retrieved] == ["call-0", "call-1"]
            assert any(row["page"] == 5 and "3.17" in row["text"]
                       for row in json.loads(retrieved[-1]["content"]))
            frame = {
                "choices": [{"delta": {"content": "Проверочный ответ."}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
            }
            return httpx.Response(200, text=f"data: {json.dumps(frame)}\n\ndata: [DONE]\n\n")

        with TestClient(app) as client:
            backend = httpx.AsyncClient(transport=httpx.MockTransport(model))
            app.state.model.http = backend
            sid = client.post("/api/sessions", json={"title": "Tracing test"}).json()["id"]
            app.state.store.add_document(sid, "test.txt", [
                ("The dataset name is ORION", 1), ("ORION confidence result 3.17.", 5),
            ])
            with client.websocket_connect(f"/api/sessions/{sid}/live") as ws:
                ws.send_json({"type": "turn", "mode": "article", "text": "Ответь голосом: проверочный вопрос."})
                while (event := ws.receive_json())["type"] != "done":
                    assert event["type"] != "error", event
            client.portal.call(backend.aclose)
        assert exports and all(path.endswith("/api/public/otel/v1/traces") for path, _ in exports)
        observations = [
            span
            for _, request in exports
            for resource in request.resource_spans
            for scope in resource.scope_spans
            for span in scope.spans
        ]
        spans = {span.name: span for span in observations}
        root, generation = spans["tutor.turn"], spans["llama.generate"]
        searches = sorted((span for span in observations if span.name == "find_material"),
                          key=lambda span: span.start_time_unix_nano)
        assert len(searches) == 2
        for number, span in enumerate(searches, 1):
            assert span.parent_span_id == root.span_id and span.trace_id == root.trace_id
            attrs = {item.key: item.value for item in span.attributes}
            round_value = next(value for key, value in attrs.items() if key.endswith(".round"))
            assert json.loads(round_value.string_value) == number
            assert ("ORION" in str(span.attributes)) is (capture_text and number == 2)
            assert "confidence" not in str(span.attributes)
        assert root.trace_id == generation.trace_id
        assert root.span_id == generation.parent_span_id
        assert sid in str(root.attributes)
        assert '"input":12' in str(generation.attributes).replace("\\", "").replace(" ", "")
        all_attributes = str(spans)
        for secret in ("private-model-token", "sk-lf-local-test", "pk-lf-local-test", "You are Visual Tutor"):
            assert secret not in all_attributes
        assert ("проверочный вопрос" in str(root.attributes)) is capture_text
        assert ("Проверочный ответ" in str(root.attributes)) is capture_text
        assert "Проверочный ответ" not in str(generation.attributes)
    finally:
        server.shutdown()
        worker.join()
        server.server_close()
