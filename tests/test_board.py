import pytest

from visual_tutor.board import Board, BoardAction, BoardError
from visual_tutor.diagram import Diagram
from visual_tutor.lesson import LessonPlan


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
def test_technical_diagram_preserves_roles_lanes_and_formula_panel():
    diagram = Diagram.model_validate({
        "nodes": [
            {"label": "Запросы", "column": 0, "lane": 0, "shape": "matrix", "tone": "blue", "latex": "Q"},
            {"label": "Ключи", "column": 0, "lane": 2, "shape": "matrix", "tone": "green", "latex": "K"},
            {"label": "Оценки", "column": 1, "lane": 1, "latex": r"QK^{\top}"},
        ],
        "edges": [
            {"source": 0, "target": 2, "kind": "flow", "latex": "Q"},
            {"source": 1, "target": 2, "kind": "flow", "latex": "K"},
            {"source": 2, "target": 0, "latex": r"q(x_{t-1}\mid x_t)"},
            {"source": 2, "target": 1, "kind": "feedback", "latex": r"\nabla_K L"},
        ],
        "sections": [{"title": "Проекции", "from_column": 0, "to_column": 0, "latex": "Q,K"}],
        "notes": [],
        "formula": {"text": "Масштабированные оценки", "latex": r"S=\frac{QK^{\top}}{\sqrt{d_k}}"},
    })
    elements = diagram.action(Board()).elements
    queries, keys, scores = [e for e in elements if "-node-" in e.id]
    assert queries.y < scores.y < keys.y
    assert queries.kind == "matrix" and queries.style.stroke != keys.style.stroke
    assert next(e for e in elements if e.kind == "group").latex == "Q,K"
    assert next(e for e in elements if e.kind == "equation").width > 500
    feedback = next(e for e in elements if e.kind == "connector" and e.edge_role == "feedback")
    assert (feedback.source, feedback.target) == (scores.id, keys.id)
    reverse = next(e for e in elements if e.kind == "connector" and e.edge_role == "reverse")
    assert (reverse.source, reverse.target) == (scores.id, queries.id)


def test_diagram_uses_short_explanatory_notes_when_nodes_repeat_their_symbols():
    diagram = Diagram.model_validate({
        "nodes": [
            {"label": "W_Q", "latex": r"\mathrm{W}_{Q}", "column": 0, "shape": "matrix"},
            {"label": "Запросы", "latex": "Q", "column": 1, "shape": "tensor"},
            {"label": "A", "latex": "A", "column": 2, "shape": "matrix"},
        ],
        "edges": [
            {"source": 0, "target": 1, "latex": ""},
            {"source": 1, "target": 2, "latex": ""},
        ],
        "notes": [{"node": 2, "text": "Карта внимания", "latex": ""}],
        "sections": [],
    })
    elements = diagram.action(Board()).elements
    labels = [(el.label, el.latex) for el in elements if "-node-" in el.id]
    assert labels == [("", r"\mathrm{W}_{Q}"), ("Запросы", "Q"), ("Карта внимания", "A")]
    assert all(el.kind != "annotation" for el in elements)


def test_lesson_places_a_long_formula_in_a_separate_panel():
    formula = r"q(x_{t-1}\mid x_t,x_0)=\frac{q(x_t\mid x_{t-1})q(x_{t-1}\mid x_0)}{q(x_t\mid x_0)}"
    plan = LessonPlan.model_validate({
        "title": "Обратный переход",
        "points": [{"text": "Вычисляем условное распределение", "latex": formula}],
        "diagram": {
            "nodes": [{"label": "", "column": 0, "shape": "circle", "latex": "x_t"},
                      {"label": "", "column": 1, "shape": "circle", "latex": "x_{t-1}"}],
            "edges": [{"source": 0, "target": 1, "kind": "feedback", "latex": ""}],
            "sections": [], "notes": [],
        },
    })
    elements = plan.action(Board(), can_continue=False).elements
    panel = next(e for e in elements if e.kind == "equation")
    point = next(e for e in elements if e.kind == "lesson_point")
    assert panel.latex == formula and not point.latex
    assert point.number == 1 and point.y >= panel.y + panel.height
