"""
PDF extraction for maritime technical manuals using PyMuPDF.

Handles multi-column layouts, detects tables via line-box analysis,
extracts figure/table captions, and preserves per-page metadata for citation.
"""

import re
import hashlib
import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)

CAPTION_PREFIXES = ("Figure", "Fig.", "Table", "Plate", "Diagram")


@dataclass
class PageBlock:
    """A single extracted text block from one PDF page."""
    text: str
    page_number: int
    block_type: str  # "text", "table", "caption"
    bbox: Tuple[float, float, float, float]  # x0, y0, x1, y1


@dataclass
class ParsedDocument:
    """Full parsed document ready for chunking."""
    content: str
    blocks: List[PageBlock]
    metadata: Dict
    doc_id: str = ""

    def __post_init__(self) -> None:
        if not self.doc_id:
            self.doc_id = hashlib.md5(self.content[:500].encode()).hexdigest()


class PDFParser:
    """
    Extract structured text from PDFs optimised for dense technical manuals.

    Strategy:
      1. Use PyMuPDF's block extraction to get positioned text blocks.
      2. Detect multi-column layout by checking block x-offsets.
      3. Flag table regions by identifying blocks surrounded by ruling lines.
      4. Tag caption blocks by matching leading phrases.
      5. Reassemble blocks in reading order (top-to-bottom, left-to-right per column).
    """

    def __init__(
        self,
        min_line_chars: int = 20,
        column_gap_threshold: float = 40.0,
        caption_prefixes: Tuple[str, ...] = CAPTION_PREFIXES,
    ) -> None:
        self.min_line_chars = min_line_chars
        self.column_gap_threshold = column_gap_threshold
        self.caption_prefixes = caption_prefixes

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def parse_file(self, file_path: str | Path) -> ParsedDocument:
        """Parse a PDF file and return a structured document."""
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"PDF not found: {file_path}")

        doc = fitz.open(str(file_path))
        blocks: List[PageBlock] = []

        for page_index in range(len(doc)):
            page = doc[page_index]
            page_num = page_index + 1
            page_blocks = self._extract_page_blocks(page, page_num)
            blocks.extend(page_blocks)

        doc.close()

        content = self._blocks_to_text(blocks)
        metadata = self._build_metadata(file_path, len(doc))

        logger.info(
            "Parsed %s: %d pages, %d blocks, %d chars",
            file_path.name,
            len(doc),
            len(blocks),
            len(content),
        )
        return ParsedDocument(content=content, blocks=blocks, metadata=metadata)

    # ------------------------------------------------------------------
    # Per-page extraction
    # ------------------------------------------------------------------

    def _extract_page_blocks(self, page: fitz.Page, page_num: int) -> List[PageBlock]:
        """Extract and classify text blocks from a single page."""
        raw_blocks = page.get_text("blocks", sort=True)
        # raw_blocks: list of (x0, y0, x1, y1, text, block_no, block_type)
        # block_type 0 = text, 1 = image

        table_regions = self._detect_table_regions(page)
        text_blocks: List[PageBlock] = []

        # detect column boundary: if blocks split into two clear x-groups
        x_starts = [b[0] for b in raw_blocks if b[6] == 0 and b[4].strip()]
        col_split = self._find_column_split(x_starts, page.rect.width)

        for b in raw_blocks:
            if b[6] != 0:  # skip image blocks
                continue
            text = b[4].strip()
            if not text or len(text) < self.min_line_chars:
                continue

            bbox = (b[0], b[1], b[2], b[3])
            block_type = self._classify_block(text, bbox, table_regions)

            text_blocks.append(PageBlock(
                text=text,
                page_number=page_num,
                block_type=block_type,
                bbox=bbox,
            ))

        if col_split is not None:
            text_blocks = self._sort_multicolumn(text_blocks, col_split)

        return text_blocks

    def _detect_table_regions(self, page: fitz.Page) -> List[Tuple[float, float, float, float]]:
        """
        Approximate table bounding boxes by finding dense ruling-line clusters.
        Returns a list of (x0, y0, x1, y1) rectangles.
        """
        drawings = page.get_drawings()
        line_rects = []
        for d in drawings:
            if d["type"] in ("l", "re"):  # line or rectangle
                r = d["rect"]
                # keep only horizontal/vertical lines long enough to be table rules
                width = r.x1 - r.x0
                height = r.y1 - r.y0
                if width > 50 or height > 20:
                    line_rects.append((r.x0, r.y0, r.x1, r.y1))

        if len(line_rects) < 3:
            return []

        # merge nearby rectangles into a single bounding box
        x0 = min(r[0] for r in line_rects)
        y0 = min(r[1] for r in line_rects)
        x1 = max(r[2] for r in line_rects)
        y1 = max(r[3] for r in line_rects)
        return [(x0, y0, x1, y1)]

    def _classify_block(
        self,
        text: str,
        bbox: Tuple[float, float, float, float],
        table_regions: List[Tuple],
    ) -> str:
        """Return 'table', 'caption', or 'text'."""
        if self._in_table_region(bbox, table_regions):
            return "table"
        stripped = text.strip()
        if any(stripped.startswith(prefix) for prefix in self.caption_prefixes):
            return "caption"
        return "text"

    @staticmethod
    def _in_table_region(
        bbox: Tuple[float, float, float, float],
        regions: List[Tuple[float, float, float, float]],
    ) -> bool:
        bx0, by0, bx1, by1 = bbox
        for rx0, ry0, rx1, ry1 in regions:
            if bx0 >= rx0 - 5 and by0 >= ry0 - 5 and bx1 <= rx1 + 5 and by1 <= ry1 + 5:
                return True
        return False

    def _find_column_split(
        self, x_starts: List[float], page_width: float
    ) -> Optional[float]:
        """
        Return the x-coordinate of a column gutter if the page appears to have
        two columns, otherwise return None.
        """
        if len(x_starts) < 6:
            return None
        mid = page_width / 2
        left = [x for x in x_starts if x < mid]
        right = [x for x in x_starts if x >= mid]
        if not left or not right:
            return None
        left_max = max(left)
        right_min = min(right)
        if right_min - left_max >= self.column_gap_threshold:
            return (left_max + right_min) / 2
        return None

    @staticmethod
    def _sort_multicolumn(
        blocks: List[PageBlock], col_split: float
    ) -> List[PageBlock]:
        """Sort blocks in two-column reading order: left col top-to-bottom, then right."""
        left = sorted([b for b in blocks if b.bbox[0] < col_split], key=lambda b: b.bbox[1])
        right = sorted([b for b in blocks if b.bbox[0] >= col_split], key=lambda b: b.bbox[1])
        return left + right

    # ------------------------------------------------------------------
    # Assembly
    # ------------------------------------------------------------------

    @staticmethod
    def _blocks_to_text(blocks: List[PageBlock]) -> str:
        parts: List[str] = []
        current_page = None
        for block in blocks:
            if block.page_number != current_page:
                if current_page is not None:
                    parts.append(f"\n--- Page {block.page_number} ---\n")
                current_page = block.page_number
            prefix = "[TABLE] " if block.block_type == "table" else ""
            parts.append(prefix + block.text)
        return "\n\n".join(parts)

    @staticmethod
    def _build_metadata(file_path: Path, num_pages: int) -> Dict:
        stat = file_path.stat()
        return {
            "source": str(file_path),
            "filename": file_path.name,
            "extension": ".pdf",
            "num_pages": num_pages,
            "size_bytes": stat.st_size,
        }
