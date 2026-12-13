import re
from collections import Counter
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from .board import Board, BoardAction, EdgeRole, Element, Style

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


Tone = Literal["blue", "green", "amber", "violet", "slate"]
Shape = Literal[
    "auto", "rectangle", "circle", "diamond", "pill", "parallelogram",
    "layer", "tensor", "matrix", "encoder", "decoder",
]


class DiagramNode(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    label: str = Field(max_length=56)
    column: int = Field(ge=0, le=4)
    lane: int | None = Field(default=None, ge=0, le=4)
    shape: Shape = "auto"
    tone: Tone | None = None
    latex: str = Field(max_length=120)


class DiagramEdge(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    source: int = Field(ge=0, le=11)
    target: int = Field(ge=0, le=11)
    label: str = Field(default="", max_length=36)
    latex: str = Field(max_length=120)
    kind: EdgeRole = "flow"


class DiagramSection(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    title: str = Field(min_length=1, max_length=60)
    from_column: int = Field(ge=0, le=4)
    to_column: int = Field(ge=0, le=4)
    tone: Tone | None = None
    latex: str = Field(default="", max_length=100)


class DiagramNote(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    node: int = Field(ge=0, le=11)
    text: str = Field(min_length=1, max_length=86)
    latex: str = Field(max_length=120)


class DiagramFormula(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    text: str = Field(max_length=150)
    latex: str = Field(min_length=1, max_length=260)


PALETTE: dict[Tone, Style] = {
    "blue": Style(fill="#e8f2fc", stroke="#326aa5"),
    "green": Style(fill="#e6f3e8", stroke="#347a52"),
    "amber": Style(fill="#fff1dc", stroke="#9b6426"),
    "violet": Style(fill="#f0eafa", stroke="#7050a1"),
    "slate": Style(fill="#eef2f7", stroke="#5b6880"),
}
NODE_STYLES = {
    "rectangle": Style(fill="#f0eafa", stroke="#645290"),
    "circle": Style(fill="#fff0e5", stroke="#9a5c37"),
    "diamond": Style(fill="#fff3d8", stroke="#956926"),
    "pill": Style(fill="#e7f6ee", stroke="#34785f"),
    "parallelogram": Style(fill="#e9f1fc", stroke="#45699b"),
    "layer": Style(fill="#eee9fb", stroke="#5b4a9a"),
    "tensor": Style(fill="#e4f4f4", stroke="#30777e"),
    "encoder": PALETTE["blue"],
    "decoder": PALETTE["blue"],
    "matrix": PALETTE["slate"],
}
EDGE_STYLES = {
    "flow": PALETTE["slate"],
    "reverse": PALETTE["blue"],
    "skip": PALETTE["green"],
    "feedback": PALETTE["violet"],
    "conditioning": PALETTE["blue"],
}
NODE_WIDTH = 200
COLUMN_STEP = 285
ROW_STEP = 174
TENSOR_LABEL = re.compile(r"\b(?:тензор\w*|карт[аы]\s+признаков|tensor|feature maps?)\b", re.IGNORECASE)
LAYER_LABEL = re.compile(
    r"\b(?:сло[йяеиёв]\w*|св[её]ртк\w*|энкод\w*|декод\w*|кодиров\w*|"
    r"layer|convolution\w*|encoder|decoder|pooling)\b",
    re.IGNORECASE,
)
MATH_LABEL_COMMAND = re.compile(r"\\(?:mathrm|mathsf|mathbf|mathit|operatorname|text|left|right)\b")
MATH_LABEL_SPACING = re.compile(r"[\s{}$]")


def notation_key(text: str) -> str:
    text = text.strip().removeprefix(r"\(").removesuffix(r"\)").removeprefix(r"\[").removesuffix(r"\]")
    return MATH_LABEL_SPACING.sub("", MATH_LABEL_COMMAND.sub("", text))


class Diagram(BaseModel):
    model_config = ConfigDict(extra="forbid")
    page_mode: Literal["new", "continue"] = "new"
    nodes: list[DiagramNode] = Field(min_length=2, max_length=12)
    edges: list[DiagramEdge] = Field(min_length=1, max_length=20)
    sections: list[DiagramSection] = Field(max_length=3)
    notes: list[DiagramNote] = Field(max_length=4)
    formula: DiagramFormula | None = None

    def rows(self, columns: list[int]) -> dict[int, float]:
        counts = Counter(node.column for node in self.nodes)
        rows = {}
        for column in columns:
            indices = [i for i, node in enumerate(self.nodes) if node.column == column]
            used = set()
            for i in indices:
                lane = self.nodes[i].lane
                if lane is not None and lane not in used:
                    rows[i] = lane
                    used.add(lane)
            center = (max(counts.values()) - counts[column]) / 2
            for position, i in enumerate(indices):
                if i in rows:
                    continue
                row = center + position
                while any(abs(row - other) < 1 for other in used):
                    row += 1
                rows[i] = row
                used.add(row)
        top = min(rows.values())
        return {i: row - top for i, row in rows.items()}

    def action(self, board: Board) -> BoardAction:
        links = {(edge.source, edge.target): edge for edge in self.edges}
        if any(source == target or max(source, target) >= len(self.nodes) for source, target in links):
            raise ValueError("diagram edges must connect two different existing nodes")

        prefix = f"diagram-{uuid4().hex[:12]}"
        top = max(
            (element.y + element.height + 70 for element in board.elements.values()
             if self.page_mode == "continue" and element.visible and element.kind not in ("connector", "graph_edge")),
            default=94,
        )
        columns = sorted({node.column for node in self.nodes})
        rows = self.rows(columns)
        captions = {
            note.node: note.text for note in self.notes if not note.latex and len(note.text) <= 42
        }
        used_captions = set()
        nodes: list[Element] = []
        for i, node in enumerate(self.nodes):
            label = node.label
            symbol = notation_key(node.latex)
            if symbol and notation_key(label) in ("", symbol):
                label = captions.get(i, "")
                if label and notation_key(label) != symbol:
                    used_captions.add(i)
                else:
                    label = ""
            shape = node.shape
            if shape in ("auto", "rectangle"):
                if TENSOR_LABEL.search(label):
                    shape = "tensor"
                elif LAYER_LABEL.search(label):
                    shape = "layer"
            if shape == "auto":
                shape = "pill" if node.column in (columns[0], columns[-1]) else "rectangle"
            height = 96 if shape in ("circle", "diamond", "matrix", "encoder", "decoder") else 84
            width = 96 if shape == "circle" and len(label) < 18 and len(node.latex) <= 24 else NODE_WIDTH
            nodes.append(Element(
                id=f"{prefix}-node-{i}", kind="neural_network_layer" if shape == "layer" else shape,
                label=label, latex=node.latex,
                x=48 + COLUMN_STEP * columns.index(node.column) + (NODE_WIDTH - width) / 2,
                y=top + ROW_STEP * rows[i] + (96 - height) / 2,
                width=width, height=height, style=PALETTE[node.tone] if node.tone else NODE_STYLES[shape],
            ))
        connectors = []
        for i, edge in enumerate(links.values()):
            role = edge.kind
            if role == "flow" and self.nodes[edge.source].column > self.nodes[edge.target].column:
                role = "reverse"
            connectors.append(Element(
                id=f"{prefix}-edge-{i}", kind="connector", label=edge.label, latex=edge.latex,
                source=nodes[edge.source].id, target=nodes[edge.target].id,
                edge_role=role, style=EDGE_STYLES[role],
            ))
        notes = {}
        for note in self.notes:
            if note.node >= len(nodes) or note.node in notes or (
                note.node in used_captions and not note.latex and note.text == captions[note.node]
            ):
                continue
            anchor = nodes[note.node]
            notes[note.node] = Element(
                id=f"{prefix}-note-{note.node}", kind="annotation", label=note.text, latex=note.latex,
                x=anchor.x + (anchor.width - NODE_WIDTH) / 2, y=anchor.y + anchor.height + 8,
                width=NODE_WIDTH, height=62,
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
            y = min(item.y for item in bounds) - 42
            width = max(item.x + item.width for item in bounds) + 16 - x
            height = max(item.y + item.height for item in bounds) + 14 - y
            if height > 1200:
                continue
            groups.append(Element(
                id=f"{prefix}-group-{len(groups)}", kind="group", label=section.title, latex=section.latex,
                x=x, y=y, width=width, height=height,
                members=[nodes[i].id for i in indices],
                style=PALETTE[section.tone or "slate"],
            ))
            grouped_columns.update(span)
        panels = []
        if self.formula:
            diagram_bottom = max(el.y + el.height for el in [*nodes, *notes.values(), *groups])
            panels.append(Element(
                id=f"{prefix}-formula", kind="equation", label=self.formula.text, latex=self.formula.latex,
                x=48, y=diagram_bottom + 104, width=max(600, NODE_WIDTH + COLUMN_STEP * (len(columns) - 1)),
                height=110, style=PALETTE["blue"],
            ))
        return BoardAction(
            op="new" if self.page_mode == "new" else "add",
            elements=[*groups, *nodes, *connectors, *notes.values(), *panels], expected_revision=board.revision,
        )
