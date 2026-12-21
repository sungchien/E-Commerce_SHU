#!/usr/bin/env python3
"""
合併 期末考/_md_source/教師參考/_group_XX_teacher.md 為統一的
期末考/_md_source/教師參考/教師版_各組期末口試評分與追問參考.md，
並移除個別暫存檔（或保留 _group_*.md 不轉成個別 PDF）。
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(r"c:\Users\Leo\Documents\GitHub\E-Commerce_SHU")
TEACHER_DIR = ROOT / "期末考" / "_md_source" / "教師參考"
OUTPUT_MD = TEACHER_DIR / "教師版_各組期末口試評分與追問參考.md"

HEADER = """# 電子商務服務｜教師專用：各組期末口試評分與追問參考手冊

| 項目 | 說明 |
| :--- | :--- |
| **課程與學期** | 電子商務服務（115 學年度第 1 學期） |
| **適用範圍** | 全班 15 組（第 01～06、08～16 組；第 07 組未繳交模組二、三，本次不出題） |
| **口試時間規範** | 閱讀與準備 **5 分鐘** ＋ 現場口試作答 **5 分鐘** |
| **核心評量主軸** | 第十五週核心命題：「每一個商業推論與策略之後，都必須有堅實的數據事證支撐」 |
| **四維度評分權重** | 觀念精準度 30% ｜ 商業邏輯連貫性 30% ｜ 實務應變與邊界意識 20% ｜ 溝通結構與事證完整度 20% |

> **使用方式**：每組獨立占一頁，方便老師於口試現場快速翻閱與即時追問；口試後可搭配錄音逐字稿與本手冊「高分關鍵數據事證」直接進行 AI 輔助初評與人工覆核。

---

"""


def main() -> int:
    part_files = sorted(TEACHER_DIR.glob("_group_*_teacher.md"))
    if not part_files:
        print("找不到任何 _group_*_teacher.md 檔案")
        return 1

    sections: list[str] = []
    for p in part_files:
        text = p.read_text(encoding="utf-8").strip()
        sections.append(text)

    merged = HEADER + "\n\n---\n\n".join(sections) + "\n"
    OUTPUT_MD.write_text(merged, encoding="utf-8")
    print(f"已合併 {len(part_files)} 組教師評分參考 -> {OUTPUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
