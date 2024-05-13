"""
DOCX parser for maritime technical manuals.

Walks paragraph and table elements in document order, preserving heading
hierarchy (H1-H4), numbered and bulleted list markers, and rendering tables
as Markdown pipe format for downstream chunking.
"""

import hashlib
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass, field

from docx import Document
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph

logger = logging.getLogger(__name__)

HEADING_STYLES = {"Heading 1", "Heading 2", "Heading 3", "Heading 4"}
HEADING_PREFIX = {
    "Heading 1": "# ",
    "Heading 2": "## ",
    "Heading 3": "### ",
    "Heading 4": "#### ",
}
LIST_BULLET_STYLES = {"List Bullet", "List Bullet 2", "List Bullet 3"}
LIST_NUMBER_STYLES = {"List Number", "List Number 2", "List Number 3"}


@dataclass
class DocxSection:
    """A logical section extracted from a DOCX document."""
    heading: str
    heading_level: int   # 1-4, 0 if no heading
    content: str
    page_hint: int       # approximate position (paragraph index)


@dataclass
class ParsedDocx:
    """Fully parsed DOCX document."""
    content: str
    sections: List[DocxSection]
    metadata: Dict
    doc_id: str = ""

    def __post_init__(self) -> None:
        if not self.doc_id:
            self.doc_id = hashlib.md5(self.content[:500].encode()).hexdigest()


class DOCXParser:
    """
    Parse DOCX files preserving heading structure, lists, and tables.

    Headings are rendered as Markdown-style prefixes so the downstream
    chunker can use them as natural split boundaries.
    """

    def __init__(self, table_format: str = "markdown") -> None:
        self.table_format = table_format
        self._list_counters: Dict[str, int] = {}

    def parse_file(self, file_path: str | Path) -> ParsedDocx:
        """Parse a DOCX file and return structured content."""
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"DOCX not found: {file_path}")

        doc = Document(str(file_path))
        self._list_counters = {}

        body_xml = doc.element.body
        parts: List[str] = []
        sections: List[DocxSection] = []
        current_heading = ""
        current_level = 0
        section_parts: List[str] = []
        para_index = 0

        for child in body_xml:
            tag = child.tag.split("}")[-1] if "}" in child.tag else child.tag
            if tag == "p":
                para = Paragraph(child, doc)
                rendered = self._render_paragraph(para)
                if rendered is None:
                    continue

                style_name = para.style.name if para.style else ""
                if style_name in HEADING_STYLES:
                    if section_parts:
                        sections.append(DocxSection(
                            heading=current_heading,
                            heading_level=current_level,
                            content="\n\n".join(section_parts),
                            page_hint=para_index,
                        ))
                        section_parts = []
                    current_heading = para.text.strip()
                    current_level = int(style_name[-1]) if style_name[-1].isdigit() else 1

                parts.append(rendered)
                section_parts.append(rendered)
                para_index += 1

            elif tag == "tbl":
                # find matching Table object
                tbl_obj = self._find_table_for_element(doc, child)
                if tbl_obj is not None:
                    rendered_table = self._render_table(tbl_obj)
                    parts.append(rendered_table)
                    section_parts.append(rendered_table)

        if section_parts:
            sections.append(DocxSection(
                heading=current_heading,
                heading_level=current_level,
                content="\n\n".join(section_parts),
                page_hint=para_index,
            ))

        content = "\n\n".join(p for p in parts if p.strip())
        metadata = self._build_metadata(file_path, len(sections))

        logger.info(
            "Parsed %s: %d sections, %d chars",
            file_path.name,
            len(sections),
            len(content),
        )
        return ParsedDocx(content=content, sections=sections, metadata=metadata)

    # ------------------------------------------------------------------
    # Paragraph rendering
    # ------------------------------------------------------------------

    def _render_paragraph(self, para: Paragraph) -> Optional[str]:
        """Render a paragraph to a string, returning None for empty paragraphs."""
        text = para.text.strip()
        if not text:
            return None

        style_name = para.style.name if para.style else ""

        if style_name in HEADING_STYLES:
            prefix = HEADING_PREFIX.get(style_name, "# ")
            return prefix + text

        if style_name in LIST_BULLET_STYLES:
            return f"- {text}"

        if style_name in LIST_NUMBER_STYLES:
            counter_key = style_name
            self._list_counters[counter_key] = self._list_counters.get(counter_key, 0) + 1
            return f"{self._list_counters[counter_key]}. {text}"
        else:
            # reset numbered list counters on non-list paragraph
            self._list_counters = {}

        return text

    # ------------------------------------------------------------------
    # Table rendering
    # ------------------------------------------------------------------

    def _render_table(self, table) -> str:
        """Render a python-docx Table as a Markdown pipe table."""
        rows = table.rows
        if not rows:
            return ""

        rendered_rows: List[List[str]] = []
        for row in rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            rendered_rows.append(cells)

        if not rendered_rows:
            return ""

        # deduplicate merged cells (python-docx repeats cell text for merged cells)
        deduped: List[List[str]] = []
        for row in rendered_rows:
            clean: List[str] = []
            prev = None
            for cell in row:
                if cell != prev:
                    clean.append(cell)
                    prev = cell
                else:
                    clean.append("")
            deduped.append(clean)

        # normalise column count
        max_cols = max(len(r) for r in deduped)
        padded = [r + [""] * (max_cols - len(r)) for r in deduped]

        lines: List[str] = []
        header = padded[0]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "|".join(["---"] * max_cols) + "|")
        for row in padded[1:]:
            lines.append("| " + " | ".join(row) + " |")

        return "\n".join(lines)

    @staticmethod
    def _find_table_for_element(doc: Document, tbl_element) -> Optional[object]:
        """Match an XML table element to a python-docx Table object."""
        for table in doc.tables:
            if table._element is tbl_element:
                return table
        return None

    @staticmethod
    def _build_metadata(file_path: Path, num_sections: int) -> Dict:
        stat = file_path.stat()
        return {
            "source": str(file_path),
            "filename": file_path.name,
            "extension": ".docx",
            "num_sections": num_sections,
            "size_bytes": stat.st_size,
        }
