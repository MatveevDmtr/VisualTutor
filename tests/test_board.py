import pytest

from visual_tutor.board import Board, BoardAction, BoardError
from visual_tutor.diagram import Diagram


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


def test_diagram_preserves_branches_and_rich_labels():
    plan = Diagram.model_validate({
        "nodes": [
            {"label": "Вход", "column": 0, "shape": "pill", "latex": "X"},
            {"label": "Запросы", "column": 1, "shape": "rectangle", "latex": r"Q=XW_Q"},
            {"label": "Условие", "column": 1, "shape": "diamond", "latex": "p>0"},
            {"label": "Результат", "column": 2, "shape": "parallelogram", "latex": ""},
        ],
        "edges": [
            {"source": 0, "target": 1, "label": "проекция", "latex": r"W_Q"},
            {"source": 0, "target": 2, "latex": ""},
            {"source": 1, "target": 3, "latex": ""},
            {"source": 2, "target": 3, "latex": ""},
        ],
        "sections": [{"title": "Подготовка", "from_column": 0, "to_column": 1}],
        "notes": [{"node": 3, "text": "Здесь сохраняем результат", "latex": r"y=\hat{y}"}],
    })
    board = Board().apply(plan.action(Board()))
    objects = list(board.elements.values())
    assert {"pill", "rectangle", "diamond", "parallelogram", "group", "annotation"} <= {
        obj.kind for obj in objects
    }
    start = next(obj for obj in objects if obj.label == "Вход")
    branches = [obj for obj in objects if obj.source == start.id]
    assert len(branches) == 2 and branches[0].latex == "W_Q"
    assert next(obj.latex for obj in objects if obj.kind == "annotation") == r"y=\hat{y}"
    assert len(next(obj.members for obj in objects if obj.kind == "group")) == 3


def test_neural_layers_and_feature_maps_use_meaningful_shapes_with_generic_model_shapes():
    plan = Diagram.model_validate({
        "nodes": [
            {"label": "Блок энкодирования", "column": 0, "shape": "rectangle", "latex": ""},
            {"label": "Карты признаков", "column": 1, "shape": "rectangle", "latex": ""},
        ],
        "edges": [{"source": 0, "target": 1, "latex": ""}],
        "sections": [],
        "notes": [],
    })
    assert [element.kind for element in plan.action(Board()).elements] == [
        "neural_network_layer", "tensor", "connector",
    ]
