#!/usr/bin/env python3
"""
批次將資料夾底下的 PDF 與 Word (.docx / .doc) 作業檔案轉換為 Markdown (.md)。

PDF 優先使用 pymupdf4llm（保留多欄版面、標題階層、行內格式與表格，較不易失真）；
若未安裝 pymupdf4llm，會自動提示安裝指令並可退回一般 PyMuPDF 轉換。
Word (.docx) 使用 python-docx 依原文順序轉換（.doc 則嘗試透過 LibreOffice 轉介）。

使用方式（於 bash / 終端機執行）：
    python convert_to_md.py
    python convert_to_md.py 模組二期末綜合作業
    python convert_to_md.py 模組二期末綜合作業 --skip-existing
    python convert_to_md.py 模組二期末綜合作業 --extract-images
    python convert_to_md.py 模組二期末綜合作業 --output-dir ./md_output
"""

from __future__ import annotations

import argparse
import inspect
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

# 確保在 Windows / Git Bash 環境輸出中文時不會發生編碼錯誤
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

try:
    import pymupdf4llm
except ImportError:
    pymupdf4llm = None

try:
    import pymupdf  # PyMuPDF
except ImportError:
    pymupdf = None

try:
    import docx as docx_pkg
    from docx import Document
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph
except ImportError:
    docx_pkg = None
    Document = None


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".doc"}
DEFAULT_TARGET_DIR = "模組二期末綜合作業"

BULLET_PATTERN = re.compile(r"^[\u2022\u2023\u25e6\u25aa\u25ab\u25cf\u25cb\u25a0\u25a1\u2043\u2219\-\*]\s+")
ORDERED_LIST_PATTERN = re.compile(r"^(\d+[\.\)）]|[（(]\d+[）)]|[一二三四五六七八九十]+、)\s*")
CJK_CHAR_RE = re.compile(r"[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]")


@dataclass
class ConvertResult:
    source: Path
    output: Optional[Path]
    status: str  # OK, WARN, SKIP, ERROR
    engine: str = ""
    pages: int = 0
    images: int = 0
    chars: int = 0
    message: str = ""


def natural_sort_key(path: Path) -> List[object]:
    """自然排序鍵值，讓 01, 02, ..., 16 依序排列。"""
    parts = re.split(r"(\d+)", str(path))
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def clean_cell_text(text: Optional[str]) -> str:
    """清理 Markdown 表格儲存格內容。"""
    if not text:
        return ""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    cleaned = re.sub(r"\n+", "<br>", cleaned)
    cleaned = cleaned.replace("|", r"\|")
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned


def rows_to_markdown_table(rows: List[List[Optional[str]]]) -> str:
    """將二維儲存格資料轉為 GitHub-Flavored Markdown 表格。"""
    if not rows:
        return ""

    max_cols = max((len(r) for r in rows), default=0)
    if max_cols < 2:
        return ""

    normalized: List[List[str]] = []
    for row in rows:
        padded = [clean_cell_text(cell) for cell in row]
        if len(padded) < max_cols:
            padded.extend([""] * (max_cols - len(padded)))
        if any(cell != "" for cell in padded):
            normalized.append(padded)

    if len(normalized) < 2:
        return ""

    header = "| " + " | ".join(normalized[0]) + " |"
    separator = "| " + " | ".join(["---"] * max_cols) + " |"
    body_lines = ["| " + " | ".join(row) + " |" for row in normalized[1:]]
    return "\n".join([header, separator, *body_lines])


def smart_join_lines(lines: List[str]) -> str:
    """合併同一段落內的多行文字，中英文接縫做適當空白處理。"""
    if not lines:
        return ""
    result = lines[0].strip()
    for nxt in lines[1:]:
        nxt = nxt.strip()
        if not nxt:
            continue
        if not result:
            result = nxt
            continue
        # 若前一字尾或後一字首是中文/全形符號，直接相接；否則補空格
        if CJK_CHAR_RE.search(result[-1]) or CJK_CHAR_RE.search(nxt[0]):
            result += nxt
        elif result.endswith("-"):
            result = result[:-1] + nxt
        else:
            result += " " + nxt
    return result


def bbox_overlap_ratio(
    inner: Tuple[float, float, float, float],
    outer: Tuple[float, float, float, float],
) -> float:
    """計算 inner bbox 落在 outer bbox 內的面積比例。"""
    ix0, iy0, ix1, iy1 = inner
    ox0, oy0, ox1, oy1 = outer
    inner_area = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inner_area <= 0:
        return 0.0
    dx = max(0.0, min(ix1, ox1) - max(ix0, ox0))
    dy = max(0.0, min(iy1, oy1) - max(iy0, oy0))
    return (dx * dy) / inner_area


def inspect_pdf_stats(pdf_path: Path) -> Tuple[int, List[int]]:
    """取得 PDF 總頁數與每頁圖片數。"""
    if pymupdf is None:
        return 0, []
    doc = pymupdf.open(pdf_path)
    try:
        per_page_images = [len(page.get_images(full=True)) for page in doc]
        return len(doc), per_page_images
    finally:
        doc.close()


def configure_pymupdf4llm_layout(disable_layout: bool = False) -> Optional[str]:
    """
    在 pymupdf4llm >= 2.x 中，預設會載入 pymupdf_layout (相依 onnxruntime)。
    在部分 Windows 環境（如舊版 VC++ runtime）載入 onnxruntime 會發生原生
    access violation 直接中斷程式，無法被 Python try/except 捕捉。
    因此啟動時先以子行程安全偵測，若載入失敗則自動改用 use_layout(False)。
    """
    if pymupdf4llm is None or not hasattr(pymupdf4llm, "use_layout"):
        return None

    if disable_layout:
        pymupdf4llm.use_layout(False)
        return "已依參數停用 pymupdf_layout，改用 pymupdf4llm 標準引擎。"

    # 僅在目前確實啟用 layout 時進行子行程探測
    if not getattr(pymupdf4llm, "_use_layout", False):
        return None

    probe = subprocess.run(
        [sys.executable, "-c", "import pymupdf.layout"],
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode != 0:
        pymupdf4llm.use_layout(False)
        return (
            "偵測到 pymupdf_layout (onnxruntime) 在此環境載入異常（常見於 Windows VC++ runtime 不相容），"
            "已自動切換為 pymupdf4llm 標準模式 (use_layout(False)) 繼續轉檔。"
        )
    return None


def resolve_to_markdown_params() -> Tuple[set, bool]:
    """取得 pymupdf4llm.to_markdown 實際支援的參數名稱集合。"""
    target_fn = pymupdf4llm.to_markdown
    # pymupdf4llm 2.x 的 to_markdown 為 (*args, **kwargs) 包裝函式，改查底層實作簽名
    sig = inspect.signature(target_fn)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if has_var_kw and hasattr(pymupdf4llm, "helpers") and hasattr(pymupdf4llm.helpers, "pymupdf_rag"):
        rag_fn = getattr(pymupdf4llm.helpers.pymupdf_rag, "to_markdown", None)
        if rag_fn is not None:
            rag_sig = inspect.signature(rag_fn)
            return set(rag_sig.parameters.keys()), True
    return set(sig.parameters.keys()), has_var_kw


def convert_pdf_with_pymupdf4llm(
    pdf_path: Path,
    group_name: str,
    extract_images: bool = False,
    image_dir: Optional[Path] = None,
) -> Tuple[str, int, int, int, List[str]]:
    """優先使用 pymupdf4llm 將 PDF 轉為結構化 Markdown。"""
    if pymupdf4llm is None:
        raise RuntimeError("尚未安裝 pymupdf4llm，請執行：pip install pymupdf4llm")

    page_count, per_page_images = inspect_pdf_stats(pdf_path)

    # 動態檢查 to_markdown 支援的參數，兼容 0.x 與 2.x 版本
    param_names, accepts_kwargs = resolve_to_markdown_params()
    kwargs = {}
    if "page_chunks" in param_names or accepts_kwargs:
        kwargs["page_chunks"] = True
    if "show_progress" in param_names:
        kwargs["show_progress"] = False
    if extract_images and ("write_images" in param_names or accepts_kwargs):
        kwargs["write_images"] = True
        if image_dir is not None and ("image_path" in param_names or accepts_kwargs):
            image_dir.mkdir(parents=True, exist_ok=True)
            kwargs["image_path"] = str(image_dir)

    raw_result = pymupdf4llm.to_markdown(str(pdf_path), **kwargs)

    low_text_pages: List[int] = []
    page_sections: List[str] = []

    if isinstance(raw_result, list):
        if page_count == 0:
            page_count = len(raw_result)
        for idx, chunk in enumerate(raw_result, start=1):
            page_text = (chunk.get("text", "") if isinstance(chunk, dict) else str(chunk)).strip()
            if idx - 1 < len(per_page_images):
                page_images = per_page_images[idx - 1]
            elif isinstance(chunk, dict):
                page_images = len(chunk.get("images", []) or [])
            else:
                page_images = 0

            non_ws_chars = len(re.sub(r"\s+", "", page_text))
            if non_ws_chars < 20 and page_images > 0:
                low_text_pages.append(idx)
                note = (
                    f"> [提示] 第 {idx} 頁幾乎無可擷取文字（可能為圖片、圖表或掃描頁），"
                    f"共含 {page_images} 張圖片。"
                )
                page_text = f"{page_text}\n\n{note}".strip() if page_text else note
            elif page_images > 0 and not extract_images:
                page_text = f"{page_text}\n\n<!-- 本頁包含 {page_images} 張圖片 -->".strip()

            page_header = f"<!-- Page {idx} / {page_count} -->"
            page_sections.append(f"{page_header}\n\n{page_text}".strip())

        body_markdown = "\n\n---\n\n".join(page_sections)
    else:
        body_markdown = str(raw_result).strip()

    total_images = sum(per_page_images)
    total_chars = len(re.sub(r"\s+", "", body_markdown))

    warnings: List[str] = []
    if page_count > 0 and (total_chars / page_count) < 40:
        warnings.append("整份文件可擷取文字偏少，可能為掃描檔或純圖片簡報")
    elif low_text_pages:
        pages_str = ", ".join(str(p) for p in low_text_pages)
        warnings.append(f"第 {pages_str} 頁幾乎無文字（含圖片）")

    header_lines = [
        "---",
        f'source_file: "{pdf_path.name}"',
        f'group_folder: "{group_name}"',
        'source_type: "pdf"',
        'converter: "pymupdf4llm"',
        f"pages: {page_count}",
        f"images: {total_images}",
        "---",
        "",
    ]
    full_md = "\n".join(header_lines) + body_markdown + "\n"
    return full_md, page_count, total_images, total_chars, warnings


def estimate_pdf_body_font_size(doc) -> float:
    """估計整份 PDF 的內文主字體大小（以字元數加權的眾數）。"""
    size_weights: Counter = Counter()
    for page in doc:
        page_dict = page.get_text("dict")
        for block in page_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    txt = span.get("text", "").strip()
                    if not txt:
                        continue
                    rounded_size = round(float(span.get("size", 11.0)), 1)
                    size_weights[rounded_size] += len(txt)

    if not size_weights:
        return 11.0
    return size_weights.most_common(1)[0][0]


def format_pdf_line(line: dict, body_size: float) -> Tuple[str, bool]:
    """將 PyMuPDF 的一行文字轉為文字與是否可能是標題的判斷。"""
    spans = line.get("spans", [])
    parts: List[str] = []
    weighted_sizes: List[float] = []
    bold_chars = 0
    total_chars = 0

    for span in spans:
        text = span.get("text", "")
        if not text:
            continue
        parts.append(text)
        stripped = text.strip()
        if stripped:
            size = float(span.get("size", body_size))
            n = len(stripped)
            weighted_sizes.extend([size] * n)
            total_chars += n
            # PyMuPDF font flags: bit 4 (16) 表示粗體
            if int(span.get("flags", 0)) & 16:
                bold_chars += n

    full_text = "".join(parts).strip()
    if not full_text:
        return "", False

    avg_size = statistics.median(weighted_sizes) if weighted_sizes else body_size
    is_mostly_bold = total_chars > 0 and (bold_chars / total_chars) >= 0.7

    if len(full_text) <= 100 and not BULLET_PATTERN.match(full_text):
        ratio = avg_size / max(body_size, 1.0)
        if ratio >= 1.45:
            return f"# {full_text}", True
        if ratio >= 1.25:
            return f"## {full_text}", True
        if ratio >= 1.12 or (ratio >= 1.05 and is_mostly_bold and len(full_text) <= 60):
            return f"### {full_text}", True

    if BULLET_PATTERN.match(full_text):
        full_text = "- " + BULLET_PATTERN.sub("", full_text)

    return full_text, False


def convert_pdf_with_pymupdf_fallback(
    pdf_path: Path,
    group_name: str,
) -> Tuple[str, int, int, int, List[str]]:
    """備援方案：未安裝 pymupdf4llm 時，改用基礎 PyMuPDF 轉為 Markdown。"""
    if pymupdf is None:
        raise RuntimeError(
            "缺少 PDF 轉檔套件，請先安裝 pymupdf4llm：pip install pymupdf4llm"
        )

    doc = pymupdf.open(pdf_path)
    try:
        page_count = len(doc)
        body_size = estimate_pdf_body_font_size(doc)
        total_images = 0
        low_text_pages: List[int] = []
        page_sections: List[str] = []

        for page_idx, page in enumerate(doc, start=1):
            page_images = len(page.get_images(full=True))
            total_images += page_images

            valid_tables: List[Tuple[Tuple[float, float, float, float], str]] = []
            try:
                finder = page.find_tables()
                for tbl in finder.tables:
                    if tbl.row_count < 2 or tbl.col_count < 2:
                        continue
                    md_table = rows_to_markdown_table(tbl.extract())
                    if md_table:
                        valid_tables.append((tuple(tbl.bbox), md_table))
            except Exception:
                valid_tables = []

            table_bboxes = [tb[0] for tb in valid_tables]

            elements: List[Tuple[float, float, str]] = []
            for bbox, md_table in valid_tables:
                elements.append((bbox[1], bbox[0], md_table))

            page_dict = page.get_text("dict", sort=True)
            for block in page_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue

                block_lines_out: List[Tuple[float, float, str, bool]] = []
                for line in block.get("lines", []):
                    lbbox = tuple(line.get("bbox", (0.0, 0.0, 0.0, 0.0)))
                    if any(bbox_overlap_ratio(lbbox, tbbox) > 0.5 for tbbox in table_bboxes):
                        continue
                    formatted, is_heading = format_pdf_line(line, body_size)
                    if formatted:
                        block_lines_out.append((lbbox[1], lbbox[0], formatted, is_heading))

                if not block_lines_out:
                    continue

                para_buffer: List[str] = []
                para_y = block_lines_out[0][0]
                para_x = block_lines_out[0][1]

                def flush_para() -> None:
                    nonlocal para_buffer
                    if para_buffer:
                        elements.append((para_y, para_x, smart_join_lines(para_buffer)))
                        para_buffer = []

                for ly, lx, text, is_heading in block_lines_out:
                    is_list = text.startswith("- ") or bool(ORDERED_LIST_PATTERN.match(text))
                    if is_heading or is_list:
                        flush_para()
                        elements.append((ly, lx, text))
                    else:
                        if not para_buffer:
                            para_y, para_x = ly, lx
                        para_buffer.append(text)
                flush_para()

            elements.sort(key=lambda item: (round(item[0], 1), round(item[1], 1)))
            page_body = "\n\n".join(el[2] for el in elements if el[2].strip()).strip()

            non_ws_chars = len(re.sub(r"\s+", "", page_body))
            if non_ws_chars < 20 and page_images > 0:
                low_text_pages.append(page_idx)
                note = (
                    f"> [提示] 第 {page_idx} 頁幾乎無可擷取文字（可能為圖片、圖表或掃描頁），"
                    f"共含 {page_images} 張圖片。"
                )
                page_body = f"{page_body}\n\n{note}".strip() if page_body else note
            elif page_images > 0:
                page_body = f"{page_body}\n\n<!-- 本頁包含 {page_images} 張圖片 -->".strip()

            page_header = f"<!-- Page {page_idx} / {page_count} -->"
            page_sections.append(f"{page_header}\n\n{page_body}".strip())

        body_markdown = "\n\n---\n\n".join(page_sections)
        total_chars = len(re.sub(r"\s+", "", body_markdown))

        warnings: List[str] = []
        if page_count > 0 and (total_chars / page_count) < 40:
            warnings.append("整份文件可擷取文字偏少，可能為掃描檔或純圖片簡報")
        elif low_text_pages:
            pages_str = ", ".join(str(p) for p in low_text_pages)
            warnings.append(f"第 {pages_str} 頁幾乎無文字（含圖片）")

        header_lines = [
            "---",
            f'source_file: "{pdf_path.name}"',
            f'group_folder: "{group_name}"',
            'source_type: "pdf"',
            'converter: "pymupdf (fallback)"',
            f"pages: {page_count}",
            f"images: {total_images}",
            "---",
            "",
        ]
        full_md = "\n".join(header_lines) + body_markdown + "\n"
        return full_md, page_count, total_images, total_chars, warnings
    finally:
        doc.close()


def format_docx_runs(paragraph: Paragraph) -> str:
    """保留 Word 段落中的粗體與斜體格式，輸出乾淨的 Markdown 文字。"""
    grouped: List[Tuple[bool, bool, str]] = []
    for run in paragraph.runs:
        text = run.text
        if not text:
            continue
        is_bold = bool(run.bold)
        is_italic = bool(run.italic)
        if grouped and grouped[-1][0] == is_bold and grouped[-1][1] == is_italic:
            prev_b, prev_i, prev_t = grouped[-1]
            grouped[-1] = (prev_b, prev_i, prev_t + text)
        else:
            grouped.append((is_bold, is_italic, text))

    if not grouped:
        return paragraph.text.strip()

    parts: List[str] = []
    for is_bold, is_italic, text in grouped:
        if not text.strip():
            parts.append(text)
            continue
        leading = text[: len(text) - len(text.lstrip())]
        trailing = text[len(text.rstrip()) :]
        core = text.strip()
        if is_bold and is_italic:
            core = f"***{core}***"
        elif is_bold:
            core = f"**{core}**"
        elif is_italic:
            core = f"*{core}*"
        parts.append(f"{leading}{core}{trailing}")

    return "".join(parts).strip()


def detect_docx_heading_level(paragraph: Paragraph) -> Optional[int]:
    """從 Word 樣式或大綱層級偵測標題層級（1~6）。"""
    style_name = (paragraph.style.name if paragraph.style else "") or ""
    style_lower = style_name.strip().lower()

    if style_lower in {"title", "標題"}:
        return 1

    match = re.match(r"^(?:heading|標題)\s*(\d+)$", style_lower)
    if match:
        return min(max(int(match.group(1)), 1), 6)

    ppr = paragraph._p.pPr
    if ppr is not None:
        outline_lvl = ppr.find("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}outlineLvl")
        if outline_lvl is not None:
            val = outline_lvl.get("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}val")
            if val is not None and val.isdigit():
                lvl = int(val) + 1
                if 1 <= lvl <= 6:
                    return lvl
    return None


def detect_docx_list_prefix(paragraph: Paragraph) -> str:
    """偵測 Word 清單樣式或項目符號縮排。"""
    style_name = ((paragraph.style.name if paragraph.style else "") or "").lower()
    ppr = paragraph._p.pPr
    indent_level = 0
    has_numpr = False

    if ppr is not None:
        numpr = ppr.find("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}numPr")
        if numpr is not None:
            has_numpr = True
            ilvl = numpr.find("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}ilvl")
            if ilvl is not None:
                val = ilvl.get("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}val")
                if val and val.isdigit():
                    indent_level = int(val)

    indent = "  " * indent_level
    if "list number" in style_name or "清單編號" in style_name:
        return f"{indent}1. "
    if "list bullet" in style_name or "清單項目" in style_name or has_numpr:
        return f"{indent}- "
    return ""


def convert_docx_table(table: Table) -> str:
    """將 python-docx Table 轉為 Markdown 表格（妥善處理水平合併儲存格）。"""
    rows_data: List[List[Optional[str]]] = []
    for row in table.rows:
        row_cells: List[Optional[str]] = []
        prev_tc = None
        for cell in row.cells:
            if cell._tc is prev_tc:
                row_cells.append("")
            else:
                cell_text = "\n".join(p.text.strip() for p in cell.paragraphs if p.text.strip())
                row_cells.append(cell_text)
                prev_tc = cell._tc
        rows_data.append(row_cells)
    return rows_to_markdown_table(rows_data)


def convert_docx_to_markdown(
    docx_path: Path,
    group_name: str,
    original_name: Optional[str] = None,
) -> Tuple[str, int, int, int, List[str]]:
    """使用 python-docx 將 Word (.docx) 依原始順序轉為 Markdown。"""
    if Document is None:
        raise RuntimeError("尚未安裝 python-docx，請先執行：pip install python-docx")

    doc = Document(str(docx_path))
    blocks: List[str] = []
    image_count = 0

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            drawings = child.findall(".//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}drawing")
            picts = child.findall(".//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}pict")
            para_imgs = len(drawings) + len(picts)
            image_count += para_imgs

            heading_lvl = detect_docx_heading_level(para)
            if heading_lvl is not None:
                plain = para.text.strip()
                if plain:
                    blocks.append(f"{'#' * heading_lvl} {plain}")
            else:
                formatted = format_docx_runs(para)
                if formatted:
                    prefix = detect_docx_list_prefix(para)
                    if prefix and not formatted.startswith(("- ", "* ", "1. ")):
                        blocks.append(f"{prefix}{formatted}")
                    else:
                        blocks.append(formatted)

            if para_imgs > 0:
                blocks.append(f"<!-- 此處包含 {para_imgs} 張內嵌圖片 -->")

        elif isinstance(child, CT_Tbl):
            table = Table(child, doc)
            md_table = convert_docx_table(table)
            if md_table:
                blocks.append(md_table)

    body_markdown = "\n\n".join(blocks).strip()
    total_chars = len(re.sub(r"\s+", "", body_markdown))
    warnings: List[str] = []
    if total_chars < 50:
        warnings.append("文件可擷取文字偏少，請確認是否多為圖片")

    src_name = original_name or docx_path.name
    header_lines = [
        "---",
        f'source_file: "{src_name}"',
        f'group_folder: "{group_name}"',
        'source_type: "word"',
        'converter: "python-docx"',
        f"images: {image_count}",
        "---",
        "",
    ]
    full_md = "\n".join(header_lines) + body_markdown + "\n"
    return full_md, 0, image_count, total_chars, warnings


def convert_legacy_doc_to_docx(doc_path: Path, temp_dir: Path) -> Path:
    """嘗試透過 LibreOffice (soffice) 將舊版 .doc 轉為 .docx。"""
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if not soffice:
        raise RuntimeError(
            "無法直接讀取舊版 .doc 檔案（系統未偵測到 LibreOffice）。"
            "請先用 Word 將此檔案另存為 .docx 或 .pdf 後再執行轉檔。"
        )
    cmd = [soffice, "--headless", "--convert-to", "docx", "--outdir", str(temp_dir), str(doc_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    converted = temp_dir / f"{doc_path.stem}.docx"
    if proc.returncode != 0 or not converted.exists():
        raise RuntimeError(f"LibreOffice 轉換 .doc 失敗：{proc.stderr.strip() or proc.stdout.strip()}")
    return converted


def discover_target_files(root_dir: Path) -> List[Path]:
    """遞迴尋找目標資料夾底下的所有 PDF 與 Word 檔案。"""
    files: List[Path] = []
    for path in root_dir.rglob("*"):
        if not path.is_file():
            continue
        if path.name.startswith(".") or path.name.startswith("~$"):
            continue
        if any(part.startswith(".") for part in path.relative_to(root_dir).parts):
            continue
        if path.suffix.lower() in SUPPORTED_EXTENSIONS:
            files.append(path)
    files.sort(key=natural_sort_key)
    return files


def resolve_output_path(src: Path, root_dir: Path, output_dir: Optional[Path]) -> Path:
    """決定輸出的 Markdown 檔案路徑。"""
    stem = src.stem
    while Path(stem).suffix.lower() in SUPPORTED_EXTENSIONS:
        stem = Path(stem).stem
    md_name = f"{stem}.md"

    if output_dir is None:
        return src.with_name(md_name)

    rel_parent = src.parent.relative_to(root_dir)
    target_parent = output_dir / rel_parent
    target_parent.mkdir(parents=True, exist_ok=True)
    return target_parent / md_name


def select_pdf_engine(requested: str) -> Tuple[Optional[str], Optional[str]]:
    """
    決定實際使用的 PDF 轉檔引擎。
    回傳 (engine_name, notice_message)。
    """
    if requested == "pymupdf4llm":
        if pymupdf4llm is not None:
            return "pymupdf4llm", None
        return None, "已指定 --engine pymupdf4llm，但目前環境未安裝。請執行：pip install pymupdf4llm"

    if requested == "pymupdf":
        if pymupdf is not None:
            return "pymupdf", None
        return None, "已指定 --engine pymupdf，但目前環境未安裝。請執行：pip install pymupdf"

    # auto：優先使用 pymupdf4llm，缺少時自動提示並退回 pymupdf
    if pymupdf4llm is not None:
        return "pymupdf4llm", None
    if pymupdf is not None:
        return (
            "pymupdf",
            "目前環境尚未安裝 pymupdf4llm，將暫時改用基礎 PyMuPDF 轉檔。"
            "若要獲得更佳的版面與表格還原效果，建議執行：pip install pymupdf4llm",
        )
    return None, "目前環境缺少 PDF 轉檔套件，請先執行：pip install pymupdf4llm"


def convert_single_file(
    src: Path,
    root_dir: Path,
    output_dir: Optional[Path],
    skip_existing: bool,
    pdf_engine: Optional[str],
    extract_images: bool,
) -> ConvertResult:
    """轉換單一 PDF 或 Word 檔案為 Markdown。"""
    out_path = resolve_output_path(src, root_dir, output_dir)
    if skip_existing and out_path.exists():
        return ConvertResult(
            source=src,
            output=out_path,
            status="SKIP",
            message="目標 .md 已存在（已略過）",
        )

    rel = src.relative_to(root_dir)
    group_name = rel.parts[0] if len(rel.parts) > 1 else root_dir.name
    ext = src.suffix.lower()

    try:
        if ext == ".pdf":
            if pdf_engine == "pymupdf4llm":
                img_dir = (out_path.parent / f"{out_path.stem}_images") if extract_images else None
                md_content, pages, images, chars, warnings = convert_pdf_with_pymupdf4llm(
                    src,
                    group_name,
                    extract_images=extract_images,
                    image_dir=img_dir,
                )
                used_engine = "pymupdf4llm"
            elif pdf_engine == "pymupdf":
                md_content, pages, images, chars, warnings = convert_pdf_with_pymupdf_fallback(
                    src, group_name
                )
                used_engine = "pymupdf"
            else:
                raise RuntimeError("缺少 PDF 轉檔套件，請執行：pip install pymupdf4llm")

        elif ext == ".docx":
            md_content, pages, images, chars, warnings = convert_docx_to_markdown(src, group_name)
            used_engine = "python-docx"

        elif ext == ".doc":
            with tempfile.TemporaryDirectory() as tmp:
                docx_path = convert_legacy_doc_to_docx(src, Path(tmp))
                md_content, pages, images, chars, warnings = convert_docx_to_markdown(
                    docx_path, group_name, original_name=src.name
                )
            used_engine = "libreoffice+python-docx"

        else:
            return ConvertResult(source=src, output=None, status="SKIP", message=f"不支援的格式：{ext}")

        out_path.write_text(md_content, encoding="utf-8")
        status = "WARN" if warnings else "OK"
        return ConvertResult(
            source=src,
            output=out_path,
            status=status,
            engine=used_engine,
            pages=pages,
            images=images,
            chars=chars,
            message="；".join(warnings),
        )
    except Exception as exc:
        return ConvertResult(
            source=src,
            output=out_path,
            status="ERROR",
            message=str(exc),
        )


def find_empty_subfolders(root_dir: Path, converted_files: Iterable[Path]) -> List[str]:
    """列出沒有任何 PDF/Word 檔案的直屬子資料夾（或無附件標記檔）。"""
    folders_with_files = {
        f.relative_to(root_dir).parts[0]
        for f in converted_files
        if len(f.relative_to(root_dir).parts) > 1
    }
    missing: List[str] = []
    for entry in sorted(root_dir.iterdir(), key=natural_sort_key):
        if entry.name.startswith("."):
            continue
        if entry.is_dir() and entry.name not in folders_with_files:
            missing.append(f"{entry.name}/ (資料夾內無 PDF/Word 檔)")
        elif entry.is_file() and "無附件" in entry.name:
            missing.append(f"{entry.name} (無附件標記)")
    return missing


def print_environment_summary(files: List[Path], pdf_engine: Optional[str], pdf_notice: Optional[str]) -> None:
    """顯示目前使用的 Python 環境與套件狀態，缺少套件時自動提示安裝指令。"""
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    print(f"Python 環境：{py_ver} ({sys.executable})")

    if pymupdf4llm is not None:
        ver = getattr(pymupdf4llm, "__version__", "installed")
        print(f"PDF  引擎  ：pymupdf4llm ({ver}) [優先使用]")
    elif pymupdf is not None:
        ver = getattr(pymupdf, "__version__", "installed")
        print(f"PDF  引擎  ：PyMuPDF ({ver}) [備援模式，未安裝 pymupdf4llm]")
    else:
        print("PDF  引擎  ：未安裝（缺少 pymupdf4llm / pymupdf）")

    if docx_pkg is not None:
        ver = getattr(docx_pkg, "__version__", "installed")
        print(f"Word 引擎  ：python-docx ({ver})")
    else:
        print("Word 引擎  ：未安裝（缺少 python-docx）")

    has_pdf = any(f.suffix.lower() == ".pdf" for f in files)
    has_word = any(f.suffix.lower() in {".docx", ".doc"} for f in files)

    missing_installs: List[str] = []
    if has_pdf and pdf_notice:
        print(f"\n[套件提示] {pdf_notice}")
        if pdf_engine is None:
            missing_installs.append("pymupdf4llm")
    if has_word and Document is None:
        print("\n[套件提示] 偵測到 Word 檔案，但目前環境尚未安裝 python-docx。請執行：pip install python-docx")
        missing_installs.append("python-docx")

    if missing_installs:
        pkgs = " ".join(missing_installs)
        print(f"[建議指令] pip install {pkgs}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="批次將資料夾底下的 PDF / Word 作業檔案轉換為 Markdown (.md)。"
    )
    parser.add_argument(
        "target_dir",
        nargs="?",
        default=DEFAULT_TARGET_DIR,
        help=f"要掃描的作業根目錄（預設：{DEFAULT_TARGET_DIR}）",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=None,
        help="選填：將轉出的 .md 統一輸出到指定資料夾（保留子資料夾結構）；未指定時儲存在原檔案同層資料夾。",
    )
    parser.add_argument(
        "--engine",
        choices=("auto", "pymupdf4llm", "pymupdf"),
        default="auto",
        help="PDF 轉檔引擎（預設 auto：優先 pymupdf4llm，未安裝時提示並退回 pymupdf）。",
    )
    parser.add_argument(
        "--no-layout",
        action="store_true",
        help="停用 pymupdf4llm 2.x 的 pymupdf_layout (onnxruntime)，改用標準 pymupdf4llm 引擎。",
    )
    parser.add_argument(
        "--extract-images",
        action="store_true",
        help="使用 pymupdf4llm 時一併將 PDF 內嵌圖片匯出至同名 _images 資料夾。",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="若對應的 .md 檔案已存在則略過，不覆寫。",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root_dir = Path(args.target_dir).resolve()

    if not root_dir.exists() or not root_dir.is_dir():
        print(f"[錯誤] 找不到資料夾：{root_dir}", file=sys.stderr)
        return 1

    output_dir = args.output_dir.resolve() if args.output_dir else None
    files = discover_target_files(root_dir)
    pdf_engine, pdf_notice = select_pdf_engine(args.engine)

    layout_notice = None
    if pdf_engine == "pymupdf4llm":
        layout_notice = configure_pymupdf4llm_layout(disable_layout=args.no_layout)

    print_environment_summary(files, pdf_engine, pdf_notice)
    if layout_notice:
        print(f"[引擎調整] {layout_notice}")
    print("-" * 72, flush=True)
    print(f"掃描目錄：{root_dir}")
    print(f"找到 {len(files)} 個待轉換檔案（支援 .pdf / .docx / .doc）")
    if output_dir:
        print(f"輸出目錄：{output_dir}")
    else:
        print("輸出位置：各原始檔案同層資料夾")
    if args.extract_images and pdf_engine != "pymupdf4llm":
        print("[提示] --extract-images 僅在使用 pymupdf4llm 引擎時生效。")
    print("-" * 72)

    results: List[ConvertResult] = []
    for idx, src in enumerate(files, start=1):
        rel_src = src.relative_to(root_dir)
        res = convert_single_file(
            src=src,
            root_dir=root_dir,
            output_dir=output_dir,
            skip_existing=args.skip_existing,
            pdf_engine=pdf_engine,
            extract_images=args.extract_images,
        )
        results.append(res)

        meta_parts: List[str] = []
        if res.engine:
            meta_parts.append(res.engine)
        if res.pages:
            meta_parts.append(f"{res.pages}頁")
        if res.images:
            meta_parts.append(f"{res.images}圖")
        if res.chars:
            meta_parts.append(f"{res.chars}字")
        meta_str = f" ({', '.join(meta_parts)})" if meta_parts else ""

        print(f"[{idx:02d}/{len(files):02d}] [{res.status:<5}] {rel_src}{meta_str}")
        if res.message:
            print(f"         -> {res.message}")

    print("-" * 72)
    ok_count = sum(1 for r in results if r.status == "OK")
    warn_count = sum(1 for r in results if r.status == "WARN")
    skip_count = sum(1 for r in results if r.status == "SKIP")
    err_count = sum(1 for r in results if r.status == "ERROR")
    print(f"轉檔完成！成功：{ok_count}，含提醒：{warn_count}，略過：{skip_count}，失敗：{err_count}")

    missing_items = find_empty_subfolders(root_dir, files)
    if missing_items:
        print("\n未包含 PDF/Word 檔案的項目：")
        for item in missing_items:
            print(f"  - {item}")

    return 1 if err_count > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
