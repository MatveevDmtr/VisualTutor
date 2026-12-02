import re
from collections import Counter
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from .board import Board, BoardAction, Element

_REQUEST = re.compile(
    r"\b(?:нарисуй(?:те)?|изобрази(?:те)?|draw|sketch)\b"
    r"|\b(?:можешь|можете|можно|пожалуйста|помоги(?:те)?)\b.{0,30}\b(?:нарисовать|изобразить)\b"
    r"|\b(?:покажи(?:те)?|объясни(?:те)?|сделай(?:те)?|построй(?:те)?|"
    r"создай(?:те)?|show|make|create|explain)\b.{0,100}"
    r"(?:\b(?:схем\w*|диаграмм\w*|diagram)\b|на доске|on the (?:white)?board)"
    r"|^\s*(?:схем[ау]|диаграмм[ау]|diagram)\s+",
    re.IGNORECASE | re.DOTALL,
)
_STRUCTURED_DIAGRAM = re.compile(r"\b(?:схем\w*|диаграмм\w*|diagram)\b", re.IGNORECASE)
_SPECIALIZED = re.compile(
    r"\b(?:график\w*|формул\w*|уравнен\w*|матриц\w*|гистограмм\w*|"
    r"теплов\w+ карт\w*|координат\w*|plot|equation|formula|matrix|histogram|heatmap)\b",
    re.IGNORECASE,
)
_EDIT_OR_NEGATION = re.compile(
    r"\b(?:не\s+(?:рисуй\w*|изображай\w*|нужно рисовать|надо рисовать|нарису\w*|изобрази\w*)|"
    r"(?:не|без)\s+.{0,30}\b(?:на доске|рисовани\w*)|"
    r"обнови\w*|измени\w*|удали\w*|очисти\w*|перерисуй\w*|"
    r"do not draw|don't draw|update|remove|clear|redraw)\b",
    re.IGNORECASE,
)
_EXPLAIN_EXISTING = re.compile(
    r"\b(?:объясни\w*|разбери\w*|explain)\s+(?:мне\s+)?(?:эт[уаой]+|текущ\w+|this|the current)\s+"
    r"(?:схем\w*|диаграмм\w*|diagram)\b",
    re.IGNORECASE,
)


def requests_diagram(text: str) -> bool:
    return bool(
        _REQUEST.search(text)
        and not _EDIT_OR_NEGATION.search(text)
        and not _EXPLAIN_EXISTING.search(text)
        and (_STRUCTURED_DIAGRAM.search(text) or not _SPECIALIZED.search(text))
    )


class DiagramNode(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    label: str = Field(min_length=1, max_length=56)
    column: int = Field(ge=0, le=3)


class DiagramEdge(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: int = Field(ge=0, le=11)
    target: int = Field(ge=0, le=11)


class Diagram(BaseModel):
    model_config = ConfigDict(extra="forbid")
    page_mode: Literal["new", "continue"] = "new"
    nodes: list[DiagramNode] = Field(min_length=2, max_length=12)
    edges: list[DiagramEdge] = Field(min_length=1, max_length=20)

    def action(self, board: Board) -> BoardAction:
        links = list(dict.fromkeys((edge.source, edge.target) for edge in self.edges))
        if any(source == target or max(source, target) >= len(self.nodes) for source, target in links):
            raise ValueError("diagram edges must connect two different existing nodes")

        prefix = f"diagram-{uuid4().hex[:12]}"
        top = max(
            (element.y + element.height + 70 for element in board.elements.values()
             if self.page_mode == "continue" and element.visible and element.kind not in ("connector", "graph_edge")),
            default=50,
        )
        columns = sorted({node.column for node in self.nodes})
        counts = Counter(node.column for node in self.nodes)
        rows: Counter[int] = Counter()
        elements: list[Element] = []
        for i, node in enumerate(self.nodes):
            row = rows[node.column] + (max(counts.values()) - counts[node.column]) / 2
            rows[node.column] += 1
            elements.append(Element(
                id=f"{prefix}-node-{i}", kind="rectangle", label=node.label,
                x=45 + 250 * columns.index(node.column), y=top + 108 * row, width=195, height=72,
            ))
        for i, (source, target) in enumerate(links):
            elements.append(Element(
                id=f"{prefix}-edge-{i}", kind="connector",
                source=elements[source].id, target=elements[target].id,
            ))
        return BoardAction(
            op="new" if self.page_mode == "new" else "add",
            elements=elements, expected_revision=board.revision,
        )
