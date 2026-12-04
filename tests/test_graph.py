import json
from uuid import uuid4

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
        answer = "diagram"
        calls = 0

        async def complete(self, messages, *_args, **_kwargs):
            self.calls += 1
            assert "question" in json.loads(messages[-1]["content"])
            return {"content": json.dumps({"format": self.answer})}

    model = FormatModel()
    assert await choose_format(model, "Напиши определение", [], "chat", True) == "text"
    assert await choose_format(model, "Нарисуй график синуса", [], "chat", True) == "board"
    assert model.calls == 0
    assert await choose_format(model, "Как устроен энкодер и декодер U-Net?", [], "chat", True) == "diagram"
    assert await choose_format(model, "Объясни без рисунка", [], "chat", True) == "text"
    model.answer = "voice"
    assert await choose_format(model, "А зачем нужны веса?", [], "chat", False) == "text"
    assert await choose_format(model, "А зачем нужны веса?", [], "chat", True, detailed=True) == "text"


class Model:
    def __init__(self):
        self.calls = 0

    async def complete(self, messages, tools, on_text, *, thinking):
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
    async def complete(self, messages, tools, on_text, *, thinking):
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
    class ProseModel:
        page_mode = "new"

        async def complete(self, messages, tools, on_text, *, thinking, response_schema=None):
            if response_schema:
                data = json.loads(messages[-1]["content"])
                assert data["answer"] == self.answer
                assert not data["current_board"] or "текущей" in data["question"]
                assert len(messages) == 2
                return {"role": "assistant", "content": json.dumps({
                    "page_mode": self.page_mode,
                    "nodes": [{"label": "Скрытое состояние" if "RNN" in self.answer else "Запросы",
                               "column": 0, "latex": "Q"},
                              {"label": "Выход" if "RNN" in self.answer else "Веса",
                               "column": 1, "latex": ""}],
                    "edges": [{"source": 0, "target": 1, "latex": ""}],
                    "sections": [],
                    "notes": [],
                })}
            self.answer = (
                "RNN переносит скрытое состояние."
                if "RNN" in messages[-1]["content"] else "На схеме запросы задают веса."
            )
            if "RNN" in self.answer:
                assert "Запросы" not in messages[0]["content"]
            on_text(self.answer)
            return {"role": "assistant", "content": self.answer}

    store = Store(tmp_path / "data.db")
    sid = store.create("Attention")["id"]
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "graph.db")) as saver:
        model = ProseModel()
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
        assert event_types.index("delta") < event_types.index("board")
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
