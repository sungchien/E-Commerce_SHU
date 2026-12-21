#!/usr/bin/env python3
"""驗證全班 15 組的 45 份 Markdown 檔案完整性、純淨度與「單一大方向情境題（無題中有題）」規範。"""

from __future__ import annotations

import re
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(r"c:\Users\Leo\Documents\GitHub\E-Commerce_SHU\期末考\_md_source")
GROUPS = [f"{i:02d}" for i in range(1, 17) if i != 7]
FORBIDDEN_EXAM_WORDS = ["參考擬答", "評分檢核", "教師專用", "高分關鍵數據事證", "標準答案", "子題一", "子題二", "子題三"]
NESTED_Q_RE = re.compile(r"\([a-c]\)|（[一二三]）|【子題")
LATEX_RE = re.compile(r"\\(?:frac|text|times|div|geq|leq|rightarrow|approx|sqrt|alpha|beta)|\$\$")


def cjk_len(text: str) -> int:
    return len(re.findall(r"[\u4e00-\u9fff]", text))


def main() -> int:
    issues: list[str] = []
    present = 0
    for g in GROUPS:
        files = [
            ("feedback", ROOT / "三次作業綜合意見" / f"第{g}組_三次作業綜合意見.md"),
            ("exam", ROOT / "期末口試試題" / f"第{g}組_期末口試試題.md"),
            ("teacher", ROOT / "教師參考" / f"_group_{g}_teacher.md"),
        ]
        row_info = []
        for kind, path in files:
            if not path.exists():
                issues.append(f"[MISSING] {kind} 第{g}組: {path.name}")
                continue
            present += 1
            txt = path.read_text(encoding="utf-8")
            n_cjk = cjk_len(txt)
            q_cnt = txt.count("？") + txt.count("?")
            if kind == "exam":
                row_info.append(f"{kind}:{n_cjk}字(問號={q_cnt})")
                if q_cnt != 1:
                    issues.append(f"[Q-COUNT] {path.name} 問號數為 {q_cnt}（應為 1）")
                if NESTED_Q_RE.search(txt):
                    issues.append(f"[NESTED] {path.name} 疑似含題中有題標記")
                # 檢查情境題段落中不可出現編號清單 1. 2.
                m = re.search(r"##\s*二、(.*?)(?=##\s*三、|\Z)", txt, re.S)
                if m and re.search(r"^\s*[123]\.\s", m.group(1), re.M):
                    issues.append(f"[MULTI-Q] {path.name} 情境題區塊內含編號子題")
                for w in FORBIDDEN_EXAM_WORDS:
                    if w in txt:
                        issues.append(f"[LEAK] 學生試題卷 {path.name} 含禁用詞：{w}")
            else:
                row_info.append(f"{kind}:{n_cjk}字")

            if LATEX_RE.search(txt):
                issues.append(f"[LATEX] {path.name} 含有殘留 LaTeX 語法")
            if "$" in txt:
                math_dollars = re.findall(r"\$[^$\n]{1,40}\$", txt)
                if math_dollars:
                    issues.append(f"[DOLLAR-MATH] {path.name} 含成對 $: {math_dollars[:3]}")
            if kind == "teacher":
                first_non_empty = next((ln.strip() for ln in txt.splitlines() if ln.strip()), "")
                if not first_non_empty.startswith("## "):
                    issues.append(f"[HEADER] {path.name} 未以 H2 (## ) 開頭：{first_non_empty[:40]}")
        print(f"第{g}組 | " + " | ".join(row_info))

    print(f"\n檔案到位：{present} / {len(GROUPS) * 3}")
    if issues:
        print("發現問題：")
        for it in issues:
            print("  -", it)
        return 1
    print("全部 45 份文件品管與單題規範驗證通過！")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
