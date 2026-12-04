#!/usr/bin/env python3
"""Qwen3-TTS MP3 변환기 - 로컬 TTS 서버

오픈소스 Qwen3-TTS 모델(Apache-2.0)을 내 컴퓨터에서 직접 실행합니다.
API 키나 유료 서비스가 필요 없습니다. 처음 실행할 때 Hugging Face에서 모델을 내려받고,
그다음부터는 인터넷 없이도 동작합니다.

설치:
    pip install -U qwen-tts

실행:
    python3 server.py                     # GPU가 있으면 1.7B, 없으면 0.6B CustomVoice 모델
    python3 server.py --model Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign   # 목소리를 글로 설명해서 만들기
    python3 server.py --model Qwen/Qwen3-TTS-12Hz-0.6B-Base          # 내 목소리 복제 (참조 음성 사용)
    python3 server.py --model ./models/Qwen3-TTS-12Hz-0.6B-CustomVoice  # 미리 받아 둔 폴더

그다음 브라우저에서 http://127.0.0.1:8000 을 엽니다.
"""
import argparse
import base64
import hashlib
import importlib.util
import io
import json
import re
import sys
import threading
import time
import traceback
import urllib.parse
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / "vendor"
MAX_BODY = 30 * 1024 * 1024   # 참조 음성 업로드를 고려한 요청 크기 상한
MAX_TEXT = 3000               # 한 번에 합성할 최대 글자 수


def log(msg):
    sys.stderr.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")
    sys.stderr.flush()


class BadRequest(Exception):
    pass


class Engine:
    """Qwen3-TTS 모델을 백그라운드에서 불러오고, 요청을 한 번에 하나씩 합성한다."""

    def __init__(self, args):
        self.args = args
        self.model_name = args.model
        self.status = "loading"
        self.error = None
        self.tts = None
        self.kind = None
        self.size = None
        self.device = None
        self.speakers = []
        self.languages = []
        self.lock = threading.Lock()
        self.prompt_cache = {}

    # ── 모델 로딩 ──────────────────────────────────────────
    def load(self):
        try:
            import torch
            from qwen_tts import Qwen3TTSModel

            device = self.args.device
            if device == "auto":
                if torch.cuda.is_available():
                    device = "cuda:0"
                elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                    device = "mps"
                else:
                    device = "cpu"
            if self.model_name == "auto":
                self.model_name = ("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice" if device.startswith("cuda")
                                   else "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice")
            dtype = self.args.dtype
            if dtype == "auto":
                dtype = "bfloat16" if device.startswith("cuda") else "float32"
            kwargs = {"device_map": device, "dtype": getattr(torch, dtype)}
            flash = self.args.flash_attn
            if flash == "on" or (flash == "auto" and device.startswith("cuda")
                                 and importlib.util.find_spec("flash_attn") is not None):
                kwargs["attn_implementation"] = "flash_attention_2"
            self.device = device

            log(f"모델 불러오는 중: {self.model_name} (장치 {device}, {dtype}"
                f"{', flash-attn' if 'attn_implementation' in kwargs else ''})")
            log("처음 실행이면 모델을 내려받느라 몇 분 걸릴 수 있습니다.")
            t0 = time.time()
            tts = Qwen3TTSModel.from_pretrained(self.model_name, **kwargs)
            self.kind = getattr(tts.model, "tts_model_type", "custom_voice")
            self.size = getattr(tts.model, "tts_model_size", None)
            self.speakers = sorted(tts.get_supported_speakers() or [])
            self.languages = sorted(tts.get_supported_languages() or ["auto"])
            self.tts = tts
            self.status = "ready"
            log(f"준비 완료 ({time.time() - t0:.0f}초) · 종류 {self.kind} · 목소리 {len(self.speakers)}개")
        except Exception as e:
            self.status = "error"
            self.error = f"{type(e).__name__}: {e}"
            traceback.print_exc()
            if isinstance(e, ImportError):
                self.error += " — 'pip install -U qwen-tts'로 설치했는지 확인하세요."

    def info(self):
        return {
            "app": "qwen3-tts-local", "status": self.status, "error": self.error,
            "model": self.model_name, "kind": self.kind, "size": self.size, "device": self.device,
            "speakers": self.speakers, "languages": self.languages,
        }

    # ── 합성 ──────────────────────────────────────────────
    def synthesize(self, req):
        if self.status != "ready":
            raise BadRequest("모델이 아직 준비되지 않았습니다." if self.status == "loading" else f"모델 로딩 실패: {self.error}")
        text = str(req.get("text") or "").strip()
        if not text:
            raise BadRequest("text가 비어 있습니다.")
        if len(text) > MAX_TEXT:
            raise BadRequest(f"한 번에 {MAX_TEXT}자까지만 합성할 수 있습니다.")
        language = str(req.get("language") or "auto").strip() or "auto"
        instruct = str(req.get("instruct") or "").strip()

        with self.lock:
            t0 = time.time()
            try:
                if self.kind == "custom_voice":
                    speaker = str(req.get("speaker") or "").strip() or (self.speakers[0] if self.speakers else None)
                    wavs, sr = self.tts.generate_custom_voice(
                        text=text, speaker=speaker, language=language, instruct=instruct or None)
                elif self.kind == "voice_design":
                    if not instruct:
                        raise BadRequest("VoiceDesign 모델은 '목소리 설명'이 필요합니다.")
                    wavs, sr = self.tts.generate_voice_design(text=text, instruct=instruct, language=language)
                elif self.kind == "base":
                    prompt = self._clone_prompt(req)
                    wavs, sr = self.tts.generate_voice_clone(text=text, language=language, voice_clone_prompt=prompt)
                else:
                    raise BadRequest(f"지원하지 않는 모델 종류: {self.kind}")
            except (ValueError, NotImplementedError) as e:   # 지원하지 않는 목소리·언어 등
                raise BadRequest(str(e)) from e
            elapsed = time.time() - t0
        return to_wav_bytes(wavs[0], sr), elapsed

    def _clone_prompt(self, req):
        b64 = str(req.get("ref_audio") or "")
        if not b64:
            raise BadRequest("Base(목소리 복제) 모델은 참조 음성이 필요합니다.")
        ref_text = str(req.get("ref_text") or "").strip()
        xvec = bool(req.get("x_vector_only")) or not ref_text
        key = hashlib.sha1(f"{b64}\0{ref_text}\0{xvec}".encode()).hexdigest()
        if key not in self.prompt_cache:
            audio, sr = wav_bytes_to_array(base64.b64decode(b64.split(",", 1)[-1]))
            self.prompt_cache[key] = self.tts.create_voice_clone_prompt(
                ref_audio=(audio, sr), ref_text=ref_text or None, x_vector_only_mode=xvec)
            while len(self.prompt_cache) > 8:
                self.prompt_cache.pop(next(iter(self.prompt_cache)))
        return self.prompt_cache[key]


def to_wav_bytes(samples, sr):
    import numpy as np
    pcm = (np.clip(np.asarray(samples, dtype=np.float32).reshape(-1), -1.0, 1.0) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def wav_bytes_to_array(data):
    import numpy as np
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            if w.getsampwidth() != 2:
                raise BadRequest("참조 음성은 16비트 WAV여야 합니다.")
            ch, sr = w.getnchannels(), w.getframerate()
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    except wave.Error as e:
        raise BadRequest(f"참조 음성을 읽지 못했습니다: {e}") from e
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    return pcm, sr


class Handler(BaseHTTPRequestHandler):
    server_version = "Qwen3TTSLocal/2.0"
    engine: Engine = None

    def _send(self, code, body, ctype="application/json; charset=utf-8", extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def do_GET(self):
        path = urllib.parse.urlsplit(self.path).path
        if path in ("/", "/index.html"):
            self._send(200, (ROOT / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/info":
            self._json(200, self.engine.info())
        elif path.startswith("/vendor/"):
            self._static(path[len("/vendor/"):])
        else:
            self._json(404, {"message": "not found"})

    def _static(self, name):
        target = (VENDOR / urllib.parse.unquote(name)).resolve()
        if VENDOR.resolve() not in target.parents or not target.is_file():
            self._json(404, {"message": "not found"})
            return
        ctype = {".js": "application/javascript", ".mjs": "application/javascript",
                 ".css": "text/css", ".txt": "text/plain; charset=utf-8"}.get(target.suffix, "application/octet-stream")
        self._send(200, target.read_bytes(), ctype)

    def do_POST(self):
        path = urllib.parse.urlsplit(self.path).path
        if path != "/api/tts":
            self._json(404, {"message": "not found"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_BODY:
            self._json(400, {"message": "요청 크기가 올바르지 않습니다."})
            return
        try:
            req = json.loads(self.rfile.read(length))
            wav, elapsed = self.engine.synthesize(req)
            self._send(200, wav, "audio/wav", {"X-Gen-Seconds": f"{elapsed:.2f}"})
        except (BadRequest, json.JSONDecodeError) as e:
            self._json(400, {"message": str(e)})
        except Exception as e:
            traceback.print_exc()
            self._json(500, {"message": f"합성 중 오류: {type(e).__name__}: {e}"})

    def log_message(self, fmt, *args):
        msg = fmt % args
        if "/api/info" not in msg:
            log(re.sub(r"\?[^\s\"]*", "", msg))


def main():
    p = argparse.ArgumentParser(description="오픈소스 Qwen3-TTS로 텍스트를 MP3로 바꾸는 로컬 웹앱")
    p.add_argument("--model", default="auto",
                   help="Hugging Face 모델 ID 또는 로컬 폴더 (기본: GPU면 1.7B-CustomVoice, 아니면 0.6B-CustomVoice)")
    p.add_argument("--device", default="auto", help="auto, cpu, cuda:0, mps 등")
    p.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    p.add_argument("--flash-attn", default="auto", choices=["auto", "on", "off"],
                   help="FlashAttention 2 사용 여부 (auto: 설치되어 있고 GPU면 사용)")
    p.add_argument("--host", default="127.0.0.1", help="다른 기기에서 접속하려면 0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()

    Handler.engine = Engine(args)
    threading.Thread(target=Handler.engine.load, daemon=True).start()

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    shown = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    log(f"웹앱 주소: http://{shown}:{args.port}  (모델은 뒤에서 불러오는 중, Ctrl+C로 종료)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
