import json

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from visual_tutor.agent import TurnContext, build_graph
from visual_tutor.board import Board
from visual_tutor.store import Store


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
            {"text": "Нарисуй мне схему механизма внимания", "mode": "chat"},
            {"configurable": {"thread_id": sid}},
            context=ctx,
        )
        assert state["history"][-1]["content"] == "Готово."
        assert store.board(sid).revision == 1
        assert store.board(sid).elements["q"].label == "Q"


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
