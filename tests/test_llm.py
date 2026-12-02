import httpx
import pytest

from visual_tutor.llm import LlamaClient


async def test_stream_merges_tools_but_never_emits_reasoning():
    async def transport(request):
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(
            200,
            text=(
                'data: {"choices":[{"delta":{"reasoning_content":"private"}}]}\n\n'
                'data: {"choices":[{"delta":{"content":"Привет", "tool_calls":[{"index":0,"id":"a",'
                '"function":{"name":"board","arguments":"{\\"op\\":"}}]}}]}\n\n'
                'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"clear\\"}"}}]}}]}\n\n'
                "data: [DONE]\n\n"
            ),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as http:
        chunks = []
        result = await LlamaClient(http, "http://localhost/v1", "test").complete(
            [{"role": "user", "content": "hi"}], [], chunks.append
        )
    assert chunks == ["Привет"]
    assert result["content"] == "Привет"
    assert result["tool_calls"][0]["function"]["arguments"] == '{"op":"clear"}'


async def test_truncated_stream_is_error():
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(200, text='data: {"choices":[{"delta":{"content":"prefix"}}]}\n\n')
        )
    ) as http:
        with pytest.raises(ValueError, match="terminated"):
            await LlamaClient(http, "http://localhost/v1", "test").complete([], [], lambda _: None)


@pytest.mark.parametrize("visible_prefix", [False, True])
async def test_disconnected_stream_retries_only_before_visible_output(visible_prefix):
    class Disconnected(httpx.AsyncByteStream):
        async def __aiter__(self):
            if visible_prefix:
                yield b'data: {"choices":[{"delta":{"content":"prefix"}}]}\n\n'
            raise httpx.RemoteProtocolError("peer closed stream")

    attempts = 0

    def transport(_request):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(200, stream=Disconnected())
        return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n')

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as http:
        client = LlamaClient(http, "http://localhost/v1", "test")
        chunks = []
        if visible_prefix:
            with pytest.raises(httpx.RemoteProtocolError):
                await client.complete([], [], chunks.append)
            assert attempts == 1 and chunks == ["prefix"]
        else:
            await client.complete([], [], chunks.append)
            assert attempts == 2 and chunks == ["ok"]
