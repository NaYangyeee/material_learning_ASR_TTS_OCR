"""在 Linux CPU 容器内部运行的 Whisper，接收受限 WAV。仅供本机桥接。"""
from contextlib import suppress
from http.server import HTTPServer, BaseHTTPRequestHandler
import io
import json
import wave
from faster_whisper import WhisperModel

engine = WhisperModel("/model", device="cpu", compute_type="int8",
                      cpu_threads=1, num_workers=1, local_files_only=True)


class Handler(BaseHTTPRequestHandler):
    timeout = 8

    def log_message(self, *args):
        pass

    def respond(self, status, obj):
        raw = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        with suppress(BrokenPipeError, ConnectionResetError):
            self.wfile.write(raw)

    def do_GET(self):
        self.respond(200 if self.path == "/health" else 404, {"engine": "whisper-tiny"})

    def do_POST(self):
        if self.path != "/wav" or self.headers.get("Content-Type") != "audio/wav":
            return self.respond(400, {"error": "Only /wav accepts audio/wav"})
        try:
            size = int(self.headers["Content-Length"])
            if not 44 <= size <= 2 * 1024**2:
                raise ValueError
            data = self.rfile.read(size)
            with wave.open(io.BytesIO(data), "rb") as src:
                c, w, hz, n, kind, _ = src.getparams()
                if not (c in (1, 2) and w == 2 and 8000 <= hz <= 48000 and kind == "NONE"
                        and 0 < n <= 30 * hz and len(src.readframes(n)) == n * w * c):
                    raise ValueError
            segments, _ = engine.transcribe(io.BytesIO(data), language="zh", beam_size=5,
                                             temperature=0, condition_on_previous_text=False)
            text = "".join(s.text for s in segments).strip()
            if not text:
                raise ValueError
            self.respond(200, {"text": text})
        except Exception:
            self.respond(422, {"error": "Invalid WAV or transcription"})


if __name__ == "__main__":
    HTTPServer(("0.0.0.0", 8082), Handler).serve_forever()
