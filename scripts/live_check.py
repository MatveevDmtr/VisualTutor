"""Exercise the public WebSocket and HTTP API against installed local models."""

import argparse
import asyncio
import base64
import json
import sys
import wave
from array import array
from io import BytesIO

import httpx
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from websockets.asyncio.client import connect


def pdf_fixture() -> bytes:
    writer = PdfWriter()
    for line in ("Introductory material", "The verification marker is ORION-742."):
        page = writer.add_blank_page(width=300, height=300)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
            }
        )
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 10 260 Td ({line}) Tj ET".encode("ascii"))
        page.replace_contents(stream)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def audio_fixture(engine, text: str, language: str) -> bytes:
    fixture = engine.synthesize(text, language)
    with wave.open(BytesIO(fixture)) as sound:
        rate = sound.getframerate()
        source = array("h", sound.readframes(sound.getnframes()))
    mono = array("h", (source[i * rate // 16000] for i in range(len(source) * 16000 // rate)))
    return mono.tobytes() + bytes(8000)


async def main(base: str, use_voice: bool):
    async with httpx.AsyncClient(base_url=base, trust_env=False, timeout=30) as http:
        assert (await http.get("/api/model")).is_success, "Configured model unavailable"
        sid = (await http.post("/api/sessions", json={"title": "Live verification"})).json()["id"]
        try:
            async with connect(base.replace("http", "ws", 1) + f"/api/sessions/{sid}/live", proxy=None) as ws:

                async def turn(text, mode="chat", voice=None, start=True):
                    if start:
                        await ws.send(
                            json.dumps({"type": "turn", "text": text, "mode": mode, "voice": voice})
                        )
                    events = []
                    async with asyncio.timeout(140):
                        while True:
                            event = json.loads(await ws.recv())
                            events.append(event)
                            if event["type"] in ("error", "voice_error"):
                                raise AssertionError(
                                    f"{event}; event sequence: {[e['type'] for e in events]}"
                                )
                            for cue in event.get("cues", []):
                                await ws.send(json.dumps({"type": "cue_played", "cue": cue}))
                            if event["type"] == "done":
                                break
                    return events

                result = await turn("Сколько будет 19+23? Ответь только числом.")
                text = "".join(e["text"] for e in result if e["type"] == "delta")
                assert "42" in text, text
                print("Text streaming:", result[-1]["metrics"], flush=True)
                result = await turn(
                    "Используй board: добавь объект text с ID proof и label Тест. В ответе напиши «Готово».",
                    "demo",
                )
                records = [e for e in result if e["type"] == "tool" and e["name"] == "board"]
                assert records and any("revision" in e["result"] for e in records), records
                board = (await http.get(f"/api/sessions/{sid}")).json()["board"]
                assert "proof" in board["elements"] and board["elements"]["proof"]["label"] == "Тест", board
                print("Native board tool, revision:", board["revision"], flush=True)

                res = await http.post(
                    f"/api/sessions/{sid}/documents?name=fixture.pdf", content=pdf_fixture()
                )
                res.raise_for_status()
                result = await turn(
                    "Найди в загруженном материале ORION и процитируй маркер с указанием файла и страницы.",
                    "article",
                )
                hits = [
                    row
                    for e in result
                    if e.get("name") == "find_material" and isinstance(e["result"], list)
                    for row in e["result"]
                ]
                assert any(row["page"] == 2 and "ORION-742" in row["text"] for row in hits), hits
                text = "".join(e["text"] for e in result if e["type"] == "delta")
                assert "ORION-742" in text and "fixture.pdf" in text and "2" in text, text
                print("Local PDF extraction, retrieval and page citation verified", flush=True)

                if use_voice:
                    from visual_tutor.config import Settings
                    from visual_tutor.voice import Voice

                    settings = Settings()
                    engine = Voice(settings.stt_model, {"ru": settings.tts_ru, "en": settings.tts_en})
                    fixtures = (
                        ("ru", "Ответь одним словом. Сколько будет два плюс два?", "плюс"),
                        ("en", "Answer in one word. How much is two plus two?", "plus"),
                    )
                    for language, prompt, term in fixtures:
                        await ws.send(json.dumps({"type": "audio_start"}))
                        frames = audio_fixture(engine, prompt, language)
                        for i in range(0, len(frames), 640):
                            await ws.send(frames[i : i + 640])
                        await ws.send(
                            json.dumps({"type": "audio_end", "voice": language, "language": language})
                        )
                        result = await turn("", start=False)
                        transcription = next(e["text"] for e in result if e["type"] == "user")
                        assert term in transcription.lower(), transcription
                        audio = [e for e in result if e["type"] == "audio"]
                        assert audio, result[-1]
                        with wave.open(BytesIO(base64.b64decode(audio[0]["wav"]))) as sound:
                            assert sound.getnframes() > 1000
                        print(
                            f"STT → local model → TTS ({language}):",
                            transcription,
                            result[-1]["metrics"],
                            flush=True,
                        )
        finally:
            turn_failure = sys.exception()
            try:
                (await http.delete(f"/api/sessions/{sid}")).raise_for_status()
            except httpx.HTTPError as cleanup_failure:
                if turn_failure is None:
                    raise
                turn_failure.add_note(
                    f"Failed to delete verification session {sid}: {type(cleanup_failure).__name__}"
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--voice", action="store_true")
    args = parser.parse_args()
    asyncio.run(main(args.base, args.voice))
