import pytest

from visual_tutor.board import Board, BoardAction, BoardError


def test_revision_and_element_identity():
    board = Board()
    board = board.apply(BoardAction(op="add", elements=[{"id": "n1", "kind": "rectangle", "label": "A"}]))
    assert board.revision == 1
    updated = board.apply(BoardAction(op="update", changes={"n1": {"label": "B"}}, expected_revision=1))
    assert updated.elements["n1"].label == "B"
    assert board.elements["n1"].label == "A"
    assert updated.revision == 2
    with pytest.raises(BoardError, match="revision"):
        updated.apply(BoardAction(op="clear", expected_revision=1))


def test_invalid_connections_and_removal():
    board = Board()
    with pytest.raises(BoardError, match="missing"):
        board.apply(
            BoardAction(
                op="add", elements=[{"id": "edge", "kind": "connector", "source": "a", "target": "b"}]
            )
        )
    board = board.apply(
        BoardAction(
            op="add",
            elements=[
                {"id": "a", "kind": "circle"},
                {"id": "b", "kind": "circle"},
                {"id": "edge", "kind": "connector", "source": "a", "target": "b"},
            ],
        )
    )
    assert set(board.apply(BoardAction(op="remove", ids=["a"])).elements) == {"b"}


def test_board_rejects_exec_and_nonfinite_geometry():
    for element in (
        {"id": "a", "kind": "script", "label": "alert(1)"},
        {"id": "a", "kind": "text", "x": float("inf")},
        {"id": "a", "kind": "text", "style": {"fill": "url(https://example.org/x)"}},
    ):
        with pytest.raises(ValueError):
            BoardAction(op="add", elements=[element])
