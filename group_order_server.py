"""本機伺服器：提供十六組亂數分派網頁，並直接將結果儲存至 report.json。

使用方式：
    python group_order_server.py
    python group_order_server.py --port 8765 --no-browser
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

BASE_DIR = Path(__file__).resolve().parent
HTML_FILE = BASE_DIR / "group_order.html"
REPORT_FILE = BASE_DIR / "report.json"


class GroupOrderHandler(BaseHTTPRequestHandler):
    """處理網頁靜態檔與 report.json 讀寫 API。"""

    def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html_path: Path) -> None:
        if not html_path.exists():
            self.send_error(HTTPStatus.NOT_FOUND, "group_order.html not found")
            return
        body = html_path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = urlparse(self.path).path

        if path in ("/", "/index.html", "/group_order.html"):
            self._send_html(HTML_FILE)
            return

        if path == "/api/health":
            self._send_json(
                {
                    "ok": True,
                    "report_path": str(REPORT_FILE),
                    "report_exists": REPORT_FILE.exists(),
                }
            )
            return

        if path == "/api/report":
            if not REPORT_FILE.exists():
                self._send_json({"exists": False, "order": []})
                return
            try:
                data = json.loads(REPORT_FILE.read_text(encoding="utf-8"))
                self._send_json(data)
            except Exception as exc:
                self._send_json(
                    {"ok": False, "error": f"讀取 report.json 失敗: {exc}"},
                    status=HTTPStatus.INTERNAL_SERVER_ERROR,
                )
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path != "/api/report":
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json({"ok": False, "error": "無效的 Content-Length"}, HTTPStatus.BAD_REQUEST)
            return

        if content_length <= 0 or content_length > 1024 * 1024:
            self._send_json({"ok": False, "error": "請求大小超出限制"}, HTTPStatus.BAD_REQUEST)
            return

        raw_body = self.rfile.read(content_length)
        try:
            data = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            self._send_json({"ok": False, "error": f"JSON 解析失敗: {exc}"}, HTTPStatus.BAD_REQUEST)
            return

        if not isinstance(data, dict) or not isinstance(data.get("order"), list):
            self._send_json(
                {"ok": False, "error": "資料格式錯誤：必須包含 order 陣列"},
                HTTPStatus.BAD_REQUEST,
            )
            return

        # 原子寫入 report.json，避免寫入中斷造成檔案毀損
        tmp_file = REPORT_FILE.with_suffix(".json.tmp")
        try:
            formatted = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
            tmp_file.write_text(formatted, encoding="utf-8")
            os.replace(tmp_file, REPORT_FILE)
        except Exception as exc:
            if tmp_file.exists():
                tmp_file.unlink(missing_ok=True)
            self._send_json(
                {"ok": False, "error": f"寫入 report.json 失敗: {exc}"},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            return

        self._send_json(
            {
                "ok": True,
                "file": REPORT_FILE.name,
                "path": str(REPORT_FILE),
                "assigned_count": len(data.get("order", [])),
            }
        )

    def log_message(self, format: str, *args) -> None:
        print(f"[Server] {self.address_string()} - {format % args}")


def create_server(host: str, port: int) -> ThreadingHTTPServer:
    for candidate_port in range(port, port + 20):
        try:
            return ThreadingHTTPServer((host, candidate_port), GroupOrderHandler)
        except OSError:
            continue
    raise RuntimeError(f"無法在 {port}~{port + 19} 之間找到可用連接埠")


def main() -> None:
    parser = argparse.ArgumentParser(description="啟動十六組順序亂數分派網頁伺服器")
    parser.add_argument("--host", default="127.0.0.1", help="監聽位址（預設 127.0.0.1）")
    parser.add_argument("--port", type=int, default=8765, help="監聽連接埠（預設 8765）")
    parser.add_argument("--no-browser", action="store_true", help="啟動時不自動開啟瀏覽器")
    args = parser.parse_args()

    server = create_server(args.host, args.port)
    actual_port = server.server_address[1]
    url = f"http://{args.host}:{actual_port}/"

    print("=" * 60)
    print("十六組順序亂數分派系統已啟動")
    print(f"網頁位址：{url}")
    print(f"輸出檔案：{REPORT_FILE}")
    print("按 Ctrl+C 即可停止伺服器")
    print("=" * 60)

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n伺服器已停止。")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
