from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

ElementId = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9_-]{1,64}$")]
Kind = Literal[
    "text",
    "equation",
    "rectangle",
    "circle",
    "diamond",
    "pill",
    "parallelogram",
    "arrow",
    "connector",
    "group",
    "matrix",
    "tensor",
    "neural_network_layer",
    "encoder",
    "decoder",
    "graph_node",
    "graph_edge",
    "coordinate_system",
    "function_plot",
    "scatter_plot",
    "heatmap",
    "vector_field",
    "image",
    "legend",
    "annotation",
    "lesson_title",
    "lesson_point",
]
SimulationKind = Literal["sine", "quadratic", "gradient_descent", "pendulum"]
EdgeRole = Literal["flow", "reverse", "skip", "feedback", "conditioning"]


class BoardError(ValueError):
    pass


class Style(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fill: str = Field(default="#eeebe5", pattern=r"^#[a-fA-F0-9]{6}$")
    stroke: str = Field(default="#443c76", pattern=r"^#[a-fA-F0-9]{6}$")


class Element(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    id: ElementId
    kind: Kind
    label: str = Field(default="", max_length=1000)
    number: int | None = Field(default=None, ge=1, le=256)
    latex: str = Field(default="", max_length=300)
    x: float = Field(default=120, ge=-2000, le=4000)
    y: float = Field(default=120, ge=-2000, le=4000)
    width: float = Field(default=160, gt=0, le=1600)
    height: float = Field(default=64, gt=0, le=1200)
    visible: bool = True
    highlighted: bool = False
    semantic_id: str = Field(default="", max_length=100)
    source: ElementId | None = None
    target: ElementId | None = None
    edge_role: EdgeRole | None = None
    members: list[ElementId] = Field(default_factory=list, max_length=64)
    values: list[list[float]] = Field(default_factory=list, max_length=128)
    simulation: SimulationKind | None = None
    parameters: dict[Literal["a", "b", "c", "rate"], float] = Field(default_factory=dict)
    animation: Literal["pulse", "fade"] | None = None
    style: Style = Field(default_factory=Style)

    @model_validator(mode="after")
    def validate_data(self) -> Self:
        if any(len(row) > 128 for row in self.values):
            raise ValueError("data rows can contain at most 128 numbers")
        if any(abs(v) > 10_000 for v in self.parameters.values()):
            raise ValueError("simulation parameter outside supported range")
        if self.kind in ("connector", "graph_edge") and (not self.source or not self.target):
            raise ValueError("connector requires source and target IDs")
        return self


class BoardAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    op: Literal["add", "update", "remove", "clear", "new"]
    expected_revision: int | None = Field(default=None, ge=0)
    elements: list[Element] = Field(default_factory=list, max_length=64)
    changes: dict[ElementId, dict] = Field(default_factory=dict, max_length=64)
    ids: list[ElementId] = Field(default_factory=list, max_length=64)


class Board(BaseModel):
    revision: int = 0
    page: int = Field(default=1, ge=1)
    elements: dict[ElementId, Element] = Field(default_factory=dict)

    def apply(self, action: BoardAction) -> Self:
        if action.expected_revision is not None and action.expected_revision != self.revision:
            raise BoardError(f"stale board revision, expected {self.revision}")
        new_page = action.op == "new" and bool(self.elements)
        elements = {} if new_page else self.elements.copy()
        if action.op == "new" and not action.elements:
            raise BoardError("a new board must contain elements")
        if action.op in ("add", "new"):
            for element in action.elements:
                if element.id in elements:
                    raise BoardError(f"element already exists: {element.id}")
                elements[element.id] = element
        elif action.op == "update":
            for key, changes in action.changes.items():
                if key not in elements:
                    raise BoardError(f"missing element: {key}")
                if "id" in changes or "kind" in changes:
                    raise BoardError("element id and kind are immutable")
                elements[key] = Element.model_validate(elements[key].model_dump() | changes)
        elif action.op == "remove":
            for key in action.ids:
                elements.pop(key, None)
            elements = {
                key: element.model_copy(update={"members": [m for m in element.members if m in elements]})
                for key, element in elements.items()
                if (not element.source or element.source in elements)
                and (not element.target or element.target in elements)
            }
        else:
            elements.clear()
        if len(elements) > 256:
            raise BoardError("board supports up to 256 elements")
        for element in elements.values():
            for link in (element.source, element.target, *element.members):
                if link is not None and link not in elements:
                    raise BoardError(f"missing linked element: {link}")
        return type(self)(revision=self.revision + 1, page=self.page + int(new_page), elements=elements)
