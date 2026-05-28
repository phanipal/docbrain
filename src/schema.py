from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
class Entity:
    label: str
    text: str
    page_num: int
    span: tuple[int, int]
    normalized: Any | None = None
    score: float | None = None


@dataclass
class PageResult:
    page_num: int
    page_type: str
    text: str = ""
    tables: list[pd.DataFrame] = field(default_factory=list)
    ocr_engine: str | None = None
    ocr_confidence: float | None = None


@dataclass
class Document:
    path: Path
    pages: list[PageResult] = field(default_factory=list)
    doc_type: str | None = None
    entities: list[Entity] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages if p.text)

    @property
    def all_tables(self) -> list[pd.DataFrame]:
        return [t for p in self.pages for t in p.tables]

    def entities_by_label(self, label: str) -> list[Entity]:
        return [e for e in self.entities if e.label == label]
