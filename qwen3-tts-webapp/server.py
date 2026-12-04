#!/usr/bin/env python3
"""Qwen3-TTS MP3 변환기 - 로컬 실행용 서버 (선택 사항)

브라우저에서 DashScope API를 직접 부르면 CORS 정책 때문에 막힐 수 있습니다.
이 서버는 index.html을 제공하면서 DashScope 호출과 오디오 다운로드를 대신 처리합니다.
파이썬 표준 라이브러리만 사용하므로 별도 설치가 필요 없습니다.

    python3 server.py            # http://127.0.0.1:8000
    python3 server.py 9000       # 포트 지정
    DASHSCOPE_API_KEY=sk-... python3 server.py   # 키를 서버에 두면 화면에서 입력 생략 가능
"""
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENDPOINTS = {
    "intl": "https://dashscope-intl.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation",
    "cn": "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation",
}
AUDIO_HOST_SUFFIX = ".aliyuncs.com"  # DashScope가 돌려주는 오디오 URL만 내려받도록 제한
MAX_BODY = 1_000_000


class Handler(BaseHTTPRequestHandler):
    server_version = "Qwen3TTSProxy/1.0"

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def do_GET(self):
        url = urllib.parse.urlsplit(self.path)
        if url.path in ("/", "/index.html"):
            self._send(200, (ROOT / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif url.path == "/api/health":
            self._json(200, {"ok": True, "app": "qwen3-tts",
                             "env_key": bool(os.environ.get("DASHSCOPE_API_KEY"))})
        elif url.path == "/api/fetch":
            self._fetch_audio(urllib.parse.parse_qs(url.query).get("url", [""])[0])
        else:
            self._json(404, {"message": "not found"})

    def do_POST(self):
        url = urllib.parse.urlsplit(self.path)
        if url.path != "/api/dashscope":
            self._json(404, {"message": "not found"})
            return
        region = urllib.parse.parse_qs(url.query).get("region", ["intl"])[0]
        endpoint = ENDPOINTS.get(region)
        if not endpoint:
            self._json(400, {"message": f"알 수 없는 리전: {region}"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_BODY:
            self._json(400, {"message": "요청 본문 크기가 올바르지 않습니다."})
            return
        body = self.rfile.read(length)

        auth = (self.headers.get("Authorization") or "").strip()
        if auth in ("", "Bearer"):
            key = os.environ.get("DASHSCOPE_API_KEY")
            if not key:
                self._json(401, {"message": "API 키가 없습니다. 화면에 입력하거나 DASHSCOPE_API_KEY를 설정하세요."})
                return
            auth = f"Bearer {key}"

        req = urllib.request.Request(endpoint, data=body, method="POST",
                                     headers={"Authorization": auth, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                self._send(r.status, r.read(), r.headers.get("Content-Type", "application/json"))
        except urllib.error.HTTPError as e:
            self._send(e.code, e.read(), e.headers.get("Content-Type", "application/json"))
        except Exception as e:  # 네트워크 오류 등
            self._json(502, {"message": f"DashScope 연결 실패: {e}"})

    def _fetch_audio(self, target):
        parts = urllib.parse.urlsplit(target)
        host = parts.hostname or ""
        if parts.scheme not in ("http", "https") or not host.endswith(AUDIO_HOST_SUFFIX):
            self._json(400, {"message": "허용되지 않은 오디오 URL입니다."})
            return
        try:
            with urllib.request.urlopen(target, timeout=120) as r:
                self._send(200, r.read(), r.headers.get("Content-Type", "application/octet-stream"))
        except urllib.error.HTTPError as e:
            self._json(e.code, {"message": f"오디오 다운로드 실패: HTTP {e.code}"})
        except Exception as e:
            self._json(502, {"message": f"오디오 다운로드 실패: {e}"})

    def log_message(self, fmt, *args):
        # 서명된 오디오 URL이 로그에 남지 않도록 쿼리 문자열은 지움
        msg = re.sub(r"\?[^\s\"]*", "", fmt % args)
        sys.stderr.write(f"[{self.log_date_time_string()}] {msg}\n")


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("PORT", 8000))
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Qwen3-TTS MP3 변환기: http://127.0.0.1:{port}  (Ctrl+C로 종료)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
