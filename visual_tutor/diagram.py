import re
from collections import Counter
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from .board import Board, BoardAction, Element, Style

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
_BOARD_REFERENCE = re.compile(
    r"\b(?:продолжи(?:те|ть)?|дополни(?:те|ть)?|уточни(?:те|ть)?|"
    r"(?:эт\w*|той же|текущ\w*|предыдущ\w*)\s+(?:схем\w*|диаграмм\w*|доск\w*)|"
    r"(?:схем\w*|диаграмм\w*|доск\w*).{0,30}(?:текущей|предыдущей)(?=[.!?]*\s*$)|"
    r"(?:continue|extend|refine)\s+(?:this|the|our)\s+(?:diagram|board)|"
    r"(?:this|current|same|previous)\s+(?:diagram|board|block|arrow)|"
    r"(?:эт\w*|выделенн\w*)\s+(?:блок\w*|стрелк\w*)|"
    r"(?:пункт\w*|point)\s+(?:номер\s+)?\d+|"
    r"(?:перв\w*|втор\w*|трет\w*|четв[её]рт\w*|пят\w*|шест\w*)\s+пункт\w*|"
    r"(?:first|second|third|fourth|fifth|sixth)\s+point)\b",
    re.IGNORECASE,
)


def refers_to_board(text: str) -> bool:
    return bool(_BOARD_REFERENCE.search(text))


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
    column: int = Field(ge=0, le=4)
    shape: Literal["auto", "rectangle", "circle", "diamond", "pill", "parallelogram", "layer", "tensor"] = "auto"
    latex: str = Field(max_length=120)


class DiagramEdge(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    source: int = Field(ge=0, le=11)
    target: int = Field(ge=0, le=11)
    label: str = Field(default="", max_length=36)
    latex: str = Field(max_length=120)


class DiagramSection(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    title: str = Field(min_length=1, max_length=60)
    from_column: int = Field(ge=0, le=4)
    to_column: int = Field(ge=0, le=4)


class DiagramNote(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    node: int = Field(ge=0, le=11)
    text: str = Field(min_length=1, max_length=86)
    latex: str = Field(max_length=120)


NODE_STYLES = {
    "rectangle": Style(fill="#f0eafa", stroke="#645290"),
    "circle": Style(fill="#fff0e5", stroke="#9a5c37"),
    "diamond": Style(fill="#fff3d8", stroke="#956926"),
    "pill": Style(fill="#e7f6ee", stroke="#34785f"),
    "parallelogram": Style(fill="#e9f1fc", stroke="#45699b"),
    "layer": Style(fill="#eee9fb", stroke="#5b4a9a"),
    "tensor": Style(fill="#e4f4f4", stroke="#30777e"),
}
TENSOR_LABEL = re.compile(r"\b(?:тензор\w*|карт[аы]\s+признаков|tensor|feature maps?)\b", re.IGNORECASE)
LAYER_LABEL = re.compile(
    r"\b(?:сло[йяеиёв]\w*|св[её]ртк\w*|энкод\w*|декод\w*|кодиров\w*|"
    r"layer|convolution\w*|encoder|decoder|pooling)\b",
    re.IGNORECASE,
)


class Diagram(BaseModel):
    model_config = ConfigDict(extra="forbid")
    page_mode: Literal["new", "continue"] = "new"
    nodes: list[DiagramNode] = Field(min_length=2, max_length=12)
    edges: list[DiagramEdge] = Field(min_length=1, max_length=20)
    sections: list[DiagramSection] = Field(max_length=3)
    notes: list[DiagramNote] = Field(max_length=4)

    def action(self, board: Board) -> BoardAction:
        links = {(edge.source, edge.target): edge for edge in self.edges}
        if any(source == target or max(source, target) >= len(self.nodes) for source, target in links):
            raise ValueError("diagram edges must connect two different existing nodes")

        prefix = f"diagram-{uuid4().hex[:12]}"
        top = max(
            (element.y + element.height + 70 for element in board.elements.values()
             if self.page_mode == "continue" and element.visible and element.kind not in ("connector", "graph_edge")),
            default=68,
        )
        columns = sorted({node.column for node in self.nodes})
        counts = Counter(node.column for node in self.nodes)
        rows: Counter[int] = Counter()
        nodes: list[Element] = []
        for i, node in enumerate(self.nodes):
            row = rows[node.column] + (max(counts.values()) - counts[node.column]) / 2
            rows[node.column] += 1
            shape = node.shape
            if shape in ("auto", "rectangle"):
                if TENSOR_LABEL.search(node.label):
                    shape = "tensor"
                elif LAYER_LABEL.search(node.label):
                    shape = "layer"
            if shape == "auto":
                shape = "pill" if node.column in (columns[0], columns[-1]) else "rectangle"
            height = 108 if shape in ("circle", "diamond") else 80
            nodes.append(Element(
                id=f"{prefix}-node-{i}", kind="neural_network_layer" if shape == "layer" else shape,
                label=node.label, latex=node.latex,
                x=48 + 288 * columns.index(node.column), y=top + 180 * row + (108 - height) / 2,
                width=182, height=height, style=NODE_STYLES[shape],
            ))
        connectors = [
            Element(
                id=f"{prefix}-edge-{i}", kind="connector", label=edge.label, latex=edge.latex,
                source=nodes[edge.source].id, target=nodes[edge.target].id,
            )
            for i, edge in enumerate(links.values())
        ]
        notes = {}
        for note in self.notes:
            if note.node >= len(nodes) or note.node in notes:
                continue
            anchor = nodes[note.node]
            notes[note.node] = Element(
                id=f"{prefix}-note-{note.node}", kind="annotation", label=note.text, latex=note.latex,
                x=anchor.x, y=anchor.y + anchor.height + 9, width=anchor.width, height=55,
            )
        groups = []
        grouped_columns = set()
        for section in self.sections:
            span = set(range(section.from_column, section.to_column + 1))
            indices = [i for i, node in enumerate(self.nodes) if node.column in span]
            if not indices or span & grouped_columns:
                continue
            bounds = [nodes[i] for i in indices] + [notes[i] for i in indices if i in notes]
            x = min(item.x for item in bounds) - 16
            y = min(item.y for item in bounds) - 37
            width = max(item.x + item.width for item in bounds) + 16 - x
            height = max(item.y + item.height for item in bounds) + 14 - y
            if height > 1200:
                continue
            groups.append(Element(
                id=f"{prefix}-group-{len(groups)}", kind="group", label=section.title,
                x=x, y=y, width=width, height=height,
                members=[nodes[i].id for i in indices],
                style=Style(fill="#f5f2fa", stroke="#a69abc"),
            ))
            grouped_columns.update(span)
        return BoardAction(
            op="new" if self.page_mode == "new" else "add",
            elements=[*groups, *nodes, *connectors, *notes.values()], expected_revision=board.revision,
        )
