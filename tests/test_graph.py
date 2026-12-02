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
