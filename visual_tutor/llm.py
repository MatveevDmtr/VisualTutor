import json
from collections.abc import Callable
from typing import Any

import httpx


class LlamaClient:
    def __init__(self, http: httpx.AsyncClient, base_url: str, model: str, key: str = ""):
        self.http = http
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.headers = {"Authorization": f"Bearer {key}"} if key else {}

    async def models(self) -> list[str]:
        response = await self.http.get(f"{self.base_url}/models", headers=self.headers)
        response.raise_for_status()
        return [item["id"] for item in response.json()["data"]]

    async def complete(
        self,
        messages: list[dict],
        tools: list[dict],
        on_text: Callable[[str], Any],
        *,
        thinking: bool = False,
        response_schema: dict | None = None,
        max_tokens: int | None = None,
    ) -> dict:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "temperature": 0.35,
            "max_tokens": (4800 if thinking else 3200) if tools else (2200 if thinking else 1100),
            "chat_template_kwargs": {"enable_thinking": thinking},
        }
        if tools:
            payload["tools"] = tools
        if response_schema is not None:
            payload["response_format"] = {"type": "json_object", "schema": response_schema}
            payload["max_tokens"] = 2400
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        chunks = []
        calls: dict[int, dict] = {}
        ended = False
        for attempt in range(2):
            try:
                async with self.http.stream(
                    "POST",
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    headers=self.headers,
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        event = line[5:].strip()
                        if event == "[DONE]":
                            ended = True
                            break
                        frame = json.loads(event)
                        if "error" in frame:
                            raise ValueError("model server reported a generation error")
                        for choice in frame.get("choices", []):
                            delta = choice.get("delta", {})
                            content = delta.get("content")
                            if content:
                                chunks.append(content)
                                on_text(content)
                            for part in delta.get("tool_calls", []):
                                call = calls.setdefault(
                                    part["index"],
                                    {
                                        "id": "",
                                        "type": "function",
                                        "function": {"name": "", "arguments": ""},
                                    },
                                )
                                if part.get("id"):
                                    call["id"] = part["id"]
                                for key in ("name", "arguments"):
                                    value = part.get("function", {}).get(key)
                                    if value:
                                        call["function"][key] += value
                break
            except (httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError):
                if attempt or chunks or calls:
                    raise
        if not ended:
            raise ValueError("model stream terminated without its SSE close marker")
        result = {"role": "assistant", "content": "".join(chunks)}
        if calls:
            result["tool_calls"] = [calls[index] for index in sorted(calls)]
            if any(not call["id"] or not call["function"]["name"] for call in result["tool_calls"]):
                raise ValueError("incomplete tool call")
        return result
