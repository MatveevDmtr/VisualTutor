import pytest

from visual_tutor.board import BoardAction, BoardError
from visual_tutor.store import Store


def test_session_board_cue_is_idempotent_and_persistent(tmp_path):
    path = tmp_path / "app.sqlite"
    store = Store(path)
    sid = store.create("Lesson")["id"]
    action = BoardAction(op="add", elements=[{"id": "a", "kind": "circle"}], expected_revision=0)
    assert store.board_action(sid, action, "cue-1").revision == 1
    assert Store(path).board_action(sid, action, "cue-1").revision == 1
    assert Store(path).board(sid).elements["a"].id == "a"
    with pytest.raises(KeyError):
        store.board("unknown")


def test_document_search_is_scoped_and_deleted(tmp_path):
    store = Store(tmp_path / "app.sqlite")
    first = store.create("First")["id"]
    second = store.create("Second")["id"]
    doc = store.add_document(first, "mnist.txt", [("Градиентный спуск обновляет веса.", 1)])
    assert store.search(first, "градиентный")[0]["page"] == 1
    assert store.search(second, "градиентный") == []
    store.delete_document(first, doc)
    assert store.search(first, "градиентный") == []


def test_evidence_is_distinct_from_explanation(tmp_path):
    store = Store(tmp_path / "app.sqlite")
    sid = store.create("First")["id"]
    assert store.knowledge(sid) == []
    store.assess(sid, "Softmax", 0.6, "Ответил правильно частично", "Нормирует вероятности")
    record = store.knowledge(sid)[0]
    assert record["score"] == 0.6
    assert record["evidence"] == "Нормирует вероятности"
    store.delete(sid)
    assert store.sessions() == []


def test_new_board_archives_previous_page_and_is_idempotent(tmp_path):
    path = tmp_path / "app.sqlite"
    store = Store(path)
    sid = store.create("Lesson")["id"]
    with store.connect() as db:
        db.execute("UPDATE session SET board=? WHERE id=?", ('{"revision":7,"elements":{}}', sid))
    first = store.board_action(sid, BoardAction(op="new", elements=[{"id": "first", "kind": "text"}]), "a")
    assert first.page == 1
    action = BoardAction(op="new", elements=[{"id": "second", "kind": "text"}], expected_revision=8)
    current = store.board_action(sid, action, "b")
    assert current.page == 2 and current.revision == 9
    assert list(current.elements) == ["second"]
    assert Store(path).board(sid, 1) == first
    assert store.board_action(sid, action, "b") == current
    with pytest.raises(BoardError):
        store.board_action(sid, BoardAction(op="new", expected_revision=8), "stale")
    with pytest.raises(KeyError):
        store.board(sid, 3)


def test_vector_index_supports_cross_language_and_delete(tmp_path):
    store = Store(tmp_path / "app.sqlite")
    sid = store.create("ML")["id"]
    doc = store.add_document(
        sid, "lesson.txt", [("An optimizer.", 1), ("A dessert.", 2)], vectors=[[1, 0], [0, 1]]
    )
    assert store.semantic_search(sid, [1, 0], 1)[0]["text"] == "An optimizer."
    store.delete_document(sid, doc)
    assert store.semantic_search(sid, [1, 0], 1) == []
