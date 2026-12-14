import json
from uuid import uuid4

import pytest
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from visual_tutor.agent import TurnContext, build_graph
from visual_tutor.board import Board
from visual_tutor.diagram import requests_diagram
from visual_tutor.dialogue import choose_format
from visual_tutor.store import Store


def test_diagram_route_distinguishes_new_schematics_from_board_edits():
    assert requests_diagram("Можешь нарисовать схему RNN?")
    assert requests_diagram("Покажи на доске, как устроена RNN")
    assert not requests_diagram("Нарисуй график синуса")
    assert not requests_diagram("Измени схему на доске")
    assert not requests_diagram("Объясни эту схему")
    assert not requests_diagram("Не рисуй схему, объясни словами")


async def test_format_selection_keeps_explicit_requests_and_supports_automatic_diagrams():
    class FormatModel:
        answer = "lesson"
        calls = 0

        async def complete(self, messages, *_args, **_kwargs):
            self.calls += 1
            assert "question" in json.loads(messages[-1]["content"])
            return {"content": json.dumps({"format": self.answer})}

    model = FormatModel()
    assert await choose_format(model, "Напиши определение", [], "chat") == "lesson"
    assert await choose_format(model, "Нарисуй график синуса", [], "chat") == "board"
    assert model.calls == 0
    assert await choose_format(model, "Как устроен энкодер и декодер U-Net?", [], "chat") == "lesson"
    assert await choose_format(model, "Объясни без рисунка", [], "chat") == "voice"
    model.answer = "voice"
    assert await choose_format(model, "А зачем нужны веса?", [], "chat") == "voice"
    assert await choose_format(model, "А зачем нужны веса?", [], "chat", detailed=True) == "lesson"


class Model:
    def __init__(self):
        self.calls = 0

    async def complete(self, messages, tools, on_text, *, thinking=False, response_schema=None, **kwargs):
        if response_schema:
            return {"content": '{"segments":[{"text":"Готово.","focus":"A"}]}'}
        self.calls += 1
        if self.calls == 1:
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "tool1",
                        "type": "function",
                        "function": {
                            "name": "board",
                            "arguments": json.dumps(
                                {
                                    "op": "add",
                                    "elements": [{"id": "a", "kind": "text", "label": "Matrix"}],
                                }
                            ),
                        },
                    },
                ],
            }
        assert any(message["role"] == "tool" for message in messages)
        on_text("Готово.")
        return {"role": "assistant", "content": "Готово."}


class InterruptedBoardModel:
    async def complete(self, messages, tools, on_text, *, thinking=False, response_schema=None, **kwargs):
        if response_schema:
            return {"content": '{"segments":[{"text":"Готово.","focus":"A"}]}'}
        tool_messages = [message for message in messages if message["role"] == "tool"]
        if len(tool_messages) == 2:
            on_text("Готово.")
            return {"role": "assistant", "content": "Готово."}
        if tool_messages:
            previous_call = next(message for message in messages if message["role"] == "assistant")[
                "tool_calls"
            ][0]
            assert isinstance(json.loads(previous_call["function"]["arguments"]), dict)
            assert "error" in json.loads(tool_messages[0]["content"])
            arguments = '{"op":"add","elements":[{"id":"q","kind":"rectangle","label":"Q"}]}'
        else:
            arguments = '{"op":"add","elements":[{"id":"q","kind":"rectangle","label":"'
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": f"board-{len(tool_messages)}",
                    "type": "function",
                    "function": {"name": "board", "arguments": arguments},
                }
            ],
        }


async def test_graph_recovers_from_truncated_board_arguments(tmp_path):
    store = Store(tmp_path / "data.db")
    sid = store.create("Attention")["id"]
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "graph.db")) as saver:
        graph = build_graph(saver)
        ctx = TurnContext(
            sid,
            InterruptedBoardModel(),
            store,
            Board(),
            lambda action: store.board_action(sid, action, "attention"),
        )
        state = await graph.ainvoke(
            {"text": "Добавь на доску прямоугольник Q", "mode": "chat"},
            {"configurable": {"thread_id": sid}},
            context=ctx,
        )
        assert state["history"][-1]["content"] == "Готово."
        assert store.board(sid).revision == 1
        assert store.board(sid).elements["q"].label == "Q"


async def test_drawing_request_in_chat_creates_scene_when_model_never_calls_a_tool(tmp_path):
    class BoardModel:
        page_mode = "new"

        async def complete(self, messages, tools, on_text, *, response_schema, **kwargs):
            data = json.loads(messages[-1]["content"])
            if "segments" in response_schema["properties"]:
                return {"role": "assistant", "content": json.dumps({
                    "introduction": "", "inputs": None, "quantities": None,
                    "segments": [{"text": "Готово.", "focus": "A"}],
                })}
            assert not data["current_board"] or "текущей" in data["question"]
            assert "answer" not in data
            is_rnn = "RNN" in data["question"]
            return {"role": "assistant", "content": json.dumps({
                "title": "RNN" if is_rnn else "Механизм внимания",
                "page_mode": self.page_mode,
                "points": [{"text": "Основная идея", "latex": "QK^T"}],
                "diagram": {
                    "nodes": [{"label": "Скрытое состояние" if is_rnn else "Запросы",
                               "column": 0, "latex": "Q"},
                              {"label": "Выход" if is_rnn else "Веса", "column": 1, "latex": ""}],
                    "edges": [{"source": 0, "target": 1, "latex": ""}],
                    "sections": [], "notes": [],
                },
            })}

    store = Store(tmp_path / "data.db")
    sid = store.create("Attention")["id"]
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "graph.db")) as saver:
        model = BoardModel()
        ctx = TurnContext(sid, model, store, Board(), lambda action: store.board_action(sid, action, uuid4().hex))
        graph = build_graph(saver)
        config = {"configurable": {"thread_id": sid}}
        events = [event async for event in graph.astream(
            {"text": "Нарисуй мне схему механизма внимания", "mode": "chat"},
            config, context=ctx, stream_mode="custom",
        )]
        assert store.board(sid).revision == 1
        assert {element.label for element in store.board(sid).elements.values()} >= {"Запросы", "Веса"}
        event_types = [event["type"] for event in events]
        assert event_types.index("board") < event_types.index("narration")
        first = store.board(sid)
        second = await graph.ainvoke({"text":"Нарисуй новую схему RNN"}, config, context=ctx)
        assert second["history"][-1]["board_page"] == 2
        assert "Скрытое состояние" in {el.label for el in store.board(sid).elements.values()}
        assert store.board(sid, 1) == first
        assert set(first.elements).isdisjoint(store.board(sid).elements)
        previous_elements = set(store.board(sid).elements)
        model.page_mode = "continue"
        continued = await graph.ainvoke({"text":"Нарисуй схему с деталями текущей"}, config, context=ctx)
        assert continued["history"][-1]["board_page"] == 2
        assert previous_elements < set(store.board(sid).elements)
        assert [el.number for el in store.board(sid).elements.values() if el.kind == "lesson_point"] == [1, 2]


async def test_graph_calls_board_tool_then_persists_visible_transcript(tmp_path):
    store = Store(tmp_path / "data.db")
    sid = store.create("Mathematics")["id"]
    config = {"configurable": {"thread_id": sid}}
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "graph.db")) as saver:
        graph = build_graph(saver)
        ctx = TurnContext(sid, Model(), store, Board(), lambda action: store.board_action(sid, action, "a1"))
        result = await graph.ainvoke({"text": "Нарисуй матрицу", "mode": "demo"}, config, context=ctx)
        assert result["history"][-1]["content"] == "Готово."
        assert len(result["history"]) == 2
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "graph.db")) as saver:
        snapshot = await build_graph(saver).aget_state(config)
        assert snapshot.values["history"][-1]["role"] == "assistant"
        assert store.board(sid).elements["a"].label == "Matrix"


@pytest.mark.parametrize("model_calls_search", [True, False])
async def test_requested_article_diagram_uses_retrieved_source(tmp_path, model_calls_search):
    class ArticleModel:
        async def complete(self, messages, tools, on_text, *, response_schema=None, **kwargs):
            fields = (response_schema or {}).get("properties", {})
            if "points" in fields:
                assert "ORION-742" in json.loads(messages[-1]["content"])["source_notes"]
                return {"content": json.dumps({
                    "title": "Article outline", "points": [{"text": "ORION-742 [Article, p. 2]", "latex": ""}],
                    "diagram": {
                        "nodes": [{"label": "ORION-742", "column": 0, "latex": ""},
                                  {"label": "Source", "column": 1, "latex": ""}],
                        "edges": [{"source": 0, "target": 1, "latex": ""}],
                        "notes": [], "sections": [],
                    },
                })}
            if "segments" in fields:
                return {"content": json.dumps({
                    "introduction": "", "inputs": None, "quantities": None,
                    "segments": [{"text": "The identifier is on page two.", "focus": "A"}],
                })}
            if messages[-1]["role"] == "tool":
                assert not kwargs.get("require_tool")
                passages = json.loads(messages[-1]["content"])
                assert passages[0]["page"] == 2 and "ORION-742" in passages[0]["text"]
                return {"role": "assistant", "content": "The document describes identifier ORION-742 on page two."}
            assert kwargs.get("require_tool")
            assert [item["function"]["name"] for item in tools] == ["find_material"]
            if not model_calls_search:
                return {"role": "assistant", "content": "An answer without consulting the document."}
            return {"role": "assistant", "content": "", "tool_calls": [{
                "type": "function", "id": "sources",
                "function": {"name": "find_material", "arguments": '{"query":"identifier"}'},
            }]}

    store = Store(tmp_path / "data.db")
    sid = store.create("Article")["id"]
    store.add_document(sid, "Article", [("The identifier is ORION-742.", 2)])
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "graph.db")) as saver:
        ctx = TurnContext(sid, ArticleModel(), store, Board(), lambda action: store.board_action(sid, action, "a1"))
        result = await build_graph(saver).ainvoke(
            {"text": "Draw a diagram of the identifier in the article.", "mode": "article", "language": "en"},
            {"configurable": {"thread_id": sid}}, context=ctx,
        )
    assert result["history"][-1]["content"] == "The identifier is on page two."
    assert any("ORION-742" in el.label for el in store.board(sid).elements.values())
