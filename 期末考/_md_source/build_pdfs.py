#!/usr/bin/env python3
"""
將 期末考/_md_source/ 底下的 Markdown 文件批次轉為排版精美的 A4 PDF。
使用 Pandoc (GFM -> HTML5) 搭配本機 Chrome Headless 列印，不依賴任何外部 CDN。
"""

from __future__ import annotations

import html
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(r"c:\Users\Leo\Documents\GitHub\E-Commerce_SHU")
EXAM_DIR = ROOT / "期末考"
MD_ROOT = EXAM_DIR / "_md_source"

PANDOC_CANDIDATES = [
    r"C:\Users\Leo\anaconda3\Scripts\pandoc.exe",
    shutil.which("pandoc") or "",
]

BROWSER_CANDIDATES = [
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]

THEMES = {
    "feedback": {
        "primary": "#0f766e",
        "primary_dark": "#115e59",
        "primary_soft": "#f0fdfa",
        "border_accent": "#5eead4",
        "badge_bg": "#ccfbf1",
        "badge_text": "#115e59",
        "footer_label": "電子商務服務｜三次作業綜合意見與學習回饋",
        "font_size": "10.6pt",
        "line_height": "1.62",
        "h2_page_break": False,
    },
    "exam": {
        "primary": "#1e3a8a",
        "primary_dark": "#172554",
        "primary_soft": "#eff6ff",
        "border_accent": "#93c5fd",
        "badge_bg": "#dbeafe",
        "badge_text": "#1e3a8a",
        "footer_label": "電子商務服務｜期末口試試題（閱讀準備 5 分鐘／口試作答 5 分鐘）",
        "font_size": "11.6pt",
        "line_height": "1.72",
        "h2_page_break": False,
    },
    "teacher": {
        "primary": "#92400e",
        "primary_dark": "#78350f",
        "primary_soft": "#fffbeb",
        "border_accent": "#fcd34d",
        "badge_bg": "#fef3c7",
        "badge_text": "#78350f",
        "footer_label": "電子商務服務｜教師專用：期末口試評分要點與追問參考",
        "font_size": "10pt",
        "line_height": "1.52",
        "h2_page_break": True,
    },
}


def find_exe(candidates: list[str], name: str) -> str:
    for c in candidates:
        if c and Path(c).exists():
            return c
    raise FileNotFoundError(f"找不到 {name} 執行檔")


def preprocess_cjk_bold(md_text: str) -> str:
    """避免 CommonMark/GFM 在中文全形標點旁無法解析 **...**，將非程式碼區段的 **...** 轉為 <strong>。"""
    import re

    parts = re.split(r"(`[^`\n]+`)", md_text)
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r"\*\*([^\n*]+?)\*\*", r"<strong>\1</strong>", parts[i])
    return "".join(parts)


def md_to_html_fragment(pandoc_exe: str, md_path: Path) -> str:
    raw_md = md_path.read_text(encoding="utf-8")
    cleaned_md = preprocess_cjk_bold(raw_md)
    proc = subprocess.run(
        [
            pandoc_exe,
            "-f",
            "gfm+hard_line_breaks",
            "-t",
            "html5",
        ],
        input=cleaned_md,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Pandoc 轉換失敗 ({md_path.name}): {proc.stderr}")
    return proc.stdout


def build_html_document(title: str, body_html: str, theme_key: str) -> str:
    t = THEMES[theme_key]
    h2_break_css = ""
    if t["h2_page_break"]:
        h2_break_css = """
        h2 { page-break-before: always; break-before: page; }
        h2:first-of-type { page-break-before: auto; break-before: auto; }
        """

    return f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="UTF-8">
<title>{html.escape(title)}</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 14mm 15mm 16mm 15mm;
    @bottom-left {{
      content: "{t['footer_label']}";
      font-family: "Microsoft JhengHei", "PingFang TC", sans-serif;
      font-size: 8.5pt;
      color: #64748b;
    }}
    @bottom-right {{
      content: "第 " counter(page) " 頁 / 共 " counter(pages) " 頁";
      font-family: "Microsoft JhengHei", "PingFang TC", sans-serif;
      font-size: 8.5pt;
      color: #64748b;
    }}
  }}

  * {{
    box-sizing: border-box;
  }}

  body {{
    font-family: "Microsoft JhengHei", "Noto Sans TC", "PingFang TC", "Segoe UI", sans-serif;
    font-size: {t['font_size']};
    line-height: {t['line_height']};
    color: #1e293b;
    margin: 0;
    padding: 0;
    word-break: break-word;
    overflow-wrap: break-word;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}

  h1 {{
    font-size: 16.5pt;
    line-height: 1.3;
    color: #ffffff;
    background: linear-gradient(135deg, {t['primary_dark']}, {t['primary']});
    padding: 12px 16px;
    border-radius: 8px;
    margin: 0 0 12px 0;
    letter-spacing: 0.02em;
  }}

  h2 {{
    font-size: 12.6pt;
    line-height: 1.35;
    color: {t['primary_dark']};
    border-left: 4px solid {t['primary']};
    padding: 3px 0 3px 10px;
    margin: 14px 0 8px 0;
    background: {t['primary_soft']};
    border-radius: 0 5px 5px 0;
    page-break-after: avoid;
    break-after: avoid;
  }}

  {h2_break_css}

  h3 {{
    font-size: 11.2pt;
    line-height: 1.35;
    color: {t['primary']};
    margin: 10px 0 5px 0;
    page-break-after: avoid;
    break-after: avoid;
  }}

  p {{
    margin: 0 0 7px 0;
    text-align: justify;
  }}

  ul, ol {{
    margin: 4px 0 8px 0;
    padding-left: 20px;
  }}

  li {{
    margin-bottom: 4px;
  }}

  li > p {{
    margin: 0 0 3px 0;
  }}

  blockquote {{
    margin: 8px 0 10px 0;
    padding: 9px 13px;
    background: {t['primary_soft']};
    border-left: 4px solid {t['primary']};
    border-radius: 0 6px 6px 0;
    color: #0f172a;
    page-break-inside: avoid;
    break-inside: avoid;
  }}

  blockquote p:last-child {{
    margin-bottom: 0;
  }}

  hr {{
    border: none;
    border-top: 1px solid #cbd5e1;
    margin: 10px 0;
  }}

  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 8px 0 10px 0;
    font-size: 9.4pt;
    line-height: 1.45;
    page-break-inside: avoid;
    break-inside: avoid;
  }}

  th, td {{
    border: 1px solid #cbd5e1;
    padding: 6px 8px;
    vertical-align: top;
    text-align: left;
  }}

  th {{
    background: {t['badge_bg']};
    color: {t['badge_text']};
    font-weight: 700;
  }}

  tr:nth-child(even) td {{
    background: #f8fafc;
  }}

  code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 9.5pt;
    background: #f1f5f9;
    color: #0f172a;
    padding: 1px 4px;
    border-radius: 3px;
  }}

  strong {{
    color: #0f172a;
  }}
</style>
</head>
<body>
{body_html}
</body>
</html>
"""


def html_to_pdf(browser_exe: str, html_path: Path, pdf_path: Path) -> None:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    file_url = html_path.resolve().as_uri()
    cmd = [
        browser_exe,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--disable-extensions",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path.resolve()}",
        file_url,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not pdf_path.exists():
        raise RuntimeError(f"Chrome 轉 PDF 失敗 ({pdf_path.name}): {proc.stderr or proc.stdout}")


def render_job(
    pandoc_exe: str,
    browser_exe: str,
    md_path: Path,
    pdf_path: Path,
    theme_key: str,
    tmp_dir: Path,
) -> int:
    body_html = md_to_html_fragment(pandoc_exe, md_path)
    full_html = build_html_document(md_path.stem, body_html, theme_key)
    html_file = tmp_dir / f"{theme_key}_{md_path.stem}.html"
    html_file.write_text(full_html, encoding="utf-8")
    html_to_pdf(browser_exe, html_file, pdf_path)

    # 讀取產出 PDF 頁數以便檢核
    try:
        import pymupdf

        doc = pymupdf.open(pdf_path)
        pages = len(doc)
        doc.close()
        return pages
    except Exception:
        return -1


def main() -> int:
    only_themes = set(sys.argv[1:]) if len(sys.argv) > 1 else {"feedback", "exam", "teacher"}
    pandoc_exe = find_exe(PANDOC_CANDIDATES, "pandoc")
    browser_exe = find_exe(BROWSER_CANDIDATES, "Chrome/Edge")
    print(f"Pandoc : {pandoc_exe}")
    print(f"Browser: {browser_exe}")

    targets = [
        (MD_ROOT / "三次作業綜合意見", EXAM_DIR / "三次作業綜合意見", "feedback"),
        (MD_ROOT / "期末口試試題", EXAM_DIR / "期末口試試題", "exam"),
        (MD_ROOT / "教師參考", EXAM_DIR / "教師參考", "teacher"),
    ]

    total = 0
    errors = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for src_dir, dst_dir, theme_key in targets:
            if theme_key not in only_themes or not src_dir.exists():
                continue
            md_files = sorted(
                p for p in src_dir.glob("*.md") if not p.name.startswith("_")
            )
            for md_path in md_files:
                pdf_path = dst_dir / f"{md_path.stem}.pdf"
                try:
                    pages = render_job(pandoc_exe, browser_exe, md_path, pdf_path, theme_key, tmp_dir)
                    total += 1
                    print(f"[OK ] [{theme_key:<8}] {pdf_path.relative_to(EXAM_DIR)} ({pages} 頁)")
                except Exception as exc:
                    errors += 1
                    print(f"[ERR] [{theme_key:<8}] {md_path.name} -> {exc}", file=sys.stderr)

    print(f"\n完成轉檔：{total} 份 PDF，錯誤：{errors} 份")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
