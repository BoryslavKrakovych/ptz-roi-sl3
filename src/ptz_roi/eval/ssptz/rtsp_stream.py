"""Кадри траєкторії через мережу, як від камери: кодування H.264/H.265 (базові кадри за зміною сцени)
з роздачею сервером mediamtx через RTSP по колу і прийомом читачем, що під'єднується посеред потоку;
або MJPEG (кожен кадр - окремий JPEG) з роздачею через HTTP (multipart/x-mixed-replace), як у камер
із потоком MJPEG.

Перевірка: у прийнятому потоці шукається повний прохід, кадри якого побітно збігаються з виходом кодера;
з нього метод отримує кадри (уже стиснені кодеком) і номери базових кадрів."""
import os
import shutil
import subprocess
import time

import numpy as np

CAMERA_ENC = {
    "h264": ["-c:v", "libx264", "-preset", "veryfast", "-x264-params", "keyint=250:scenecut=40:bframes=0:threads=1"],
    # x265 ставить базовий кадр за зміною сцени лише з B-кадрами -> їх кількість за замовчуванням
    "h265": ["-c:v", "libx265", "-preset", "veryfast", "-x265-params", "keyint=250:scenecut=40:log-level=error"],
    # сталий інтервал 1 с (30 кадрів), як у більшості IP-камер
    "h264-gop30": ["-c:v", "libx264", "-preset", "veryfast", "-x264-params",
                   "keyint=30:min-keyint=30:scenecut=0:bframes=0:threads=1"],
    "h265-gop30": ["-c:v", "libx265", "-preset", "veryfast", "-x265-params",
                   "keyint=30:min-keyint=30:scenecut=0:log-level=error"],
    # MJPEG через HTTP: кожен кадр - JPEG (стандартні таблиці Хаффмана, як у кодерів камер), q=5
    "mjpeg": ["-c:v", "mjpeg", "-q:v", "5", "-huffman", "default"],
}
RAW_FMT = {"h264": "h264", "h265": "hevc", "h264-gop30": "h264", "h265-gop30": "hevc", "mjpeg": "mjpeg"}
PIX_FMT = {"mjpeg": "yuvj420p"}                  # JPEG - повний діапазон яскравості
HTTP_CODECS = {"mjpeg"}                          # роздача через HTTP, а не RTSP
PORT = 8554


def pix_fmt(codec):
    return PIX_FMT.get(codec, "yuv420p")


def _free_port():
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _receive_http(enc, name, codec, n, rec, realtime=False):
    """HTTP-сервер MJPEG (ffmpeg, multipart/x-mixed-replace) роздає <enc> по колу; читач бере 2n+30 кадрів."""
    port = _free_port()
    url = f"http://127.0.0.1:{port}/{name}"
    srv = subprocess.Popen(["ffmpeg", "-v", "error", *(["-re"] if realtime else []), "-stream_loop", "-1",
                            "-i", enc, "-c", "copy", "-f", "mpjpeg", "-listen", "1", url],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(60):                      # сервер ще не слухає -> повтор
            r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "mpjpeg", "-i", url, "-c", "copy",
                                "-frames:v", str(2 * n + 30), "-f", RAW_FMT[codec], rec],
                               capture_output=True, timeout=3600)
            if r.returncode == 0 and os.path.exists(rec) and os.path.getsize(rec) > 0:
                return
            time.sleep(0.5)
        raise RuntimeError(f"{name}: HTTP MJPEG receive failed: {r.stderr.decode()[-300:]}")
    finally:
        srv.kill()
        srv.wait()


class Server:
    """mediamtx: шлях <name> роздає <src_dir>/<name>.mkv по колу; публікатор стартує на запит читача."""

    def __init__(self, mediamtx, work_dir, realtime=False):
        self.dir = os.path.abspath(work_dir)
        self.realtime = realtime
        os.makedirs(self.dir, exist_ok=True)
        re_ = "-re " if realtime else ""
        cfg = os.path.join(self.dir, "mediamtx.yml")
        with open(cfg, "w") as f:
            f.write(f"rtspAddress: :{PORT}\nrtmp: no\nhls: no\nwebrtc: no\nsrt: no\napi: no\n"
                    "writeQueueSize: 262144\nreadTimeout: 3600s\nwriteTimeout: 3600s\npaths:\n"
                    "  all_others:\n"
                    f"    runOnDemand: ffmpeg -v error {re_}-stream_loop -1 -i {self.dir}/$MTX_PATH.mkv "
                    f"-c copy -f rtsp -rtsp_transport tcp rtsp://127.0.0.1:{PORT}/$MTX_PATH\n"
                    "    runOnDemandStartTimeout: 60s\n    runOnDemandCloseAfter: 1s\n")
        self.proc = subprocess.Popen([mediamtx, cfg], cwd=self.dir, stdout=open(cfg + ".log", "w"),
                                     stderr=subprocess.STDOUT)
        time.sleep(2)

    def close(self):
        self.proc.terminate()
        self.proc.wait()


def _run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, **kw).stdout


def _md5_frames(path):
    # прийнятий потік починається посеред групи кадрів: кадри до першого базового декодер відкидає з помилками
    out = subprocess.run(["ffmpeg", "-v", "quiet", "-i", path, "-map", "0:v", "-f", "framemd5", "-"],
                         capture_output=True).stdout.decode()
    return [ln.split(",")[-1].strip() for ln in out.splitlines() if ln and not ln.startswith("#")]


def _iframes(path):
    out = _run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=pict_type",
                "-of", "csv=p=0", path]).decode().split()
    return [i for i, t in enumerate(out) if t.strip(",") == "I"]


def encode(frames, codec, path, fps=30):
    """Кодує кадри (BGR uint8, однаковий розмір) як камера; повертає кількість кадрів."""
    proc, n = None, 0
    for fr in frames:
        if proc is None:
            h, w = fr.shape[:2]
            proc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                     "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", *CAMERA_ENC[codec],
                                     "-pix_fmt", pix_fmt(codec), path], stdin=subprocess.PIPE)
        proc.stdin.write(np.ascontiguousarray(fr).tobytes())
        n += 1
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg encode failed")
    return n


def receive(server, name, codec, n, attempts=3):
    """Читає потік <name> через RTSP або HTTP (MJPEG) - два проходи + запас; повертає
    (шлях, зсув повного проходу, інфо)."""
    enc = os.path.join(server.dir, name + ".mkv")
    m_enc = _md5_frames(enc)
    if len(m_enc) != n:
        raise RuntimeError(f"{name}: encoder produced {len(m_enc)} frames of {n}")
    rec = os.path.join(server.dir, f"{name}.rx.{RAW_FMT[codec]}")
    for a in range(attempts):
        t0 = time.time()
        if codec in HTTP_CODECS:
            _receive_http(enc, name, codec, n, rec, getattr(server, "realtime", False))
        else:
            _run(["ffmpeg", "-v", "error", "-y", "-rtsp_transport", "tcp", "-i", f"rtsp://127.0.0.1:{PORT}/{name}",
                  "-c", "copy", "-frames:v", str(2 * n + 30), "-f", RAW_FMT[codec], rec], timeout=3600)
        t_rx = time.time() - t0
        m_rec = _md5_frames(rec)
        off = next((j for j in range(len(m_rec) - n + 1) if m_rec[j:j + n] == m_enc), None)
        if off is not None:
            return rec, off, {"frames": n, "frames_received": len(m_rec), "offset": off, "attempt": a,
                              "receive_s": round(t_rx, 1), "bytes": os.path.getsize(rec)}
    raise RuntimeError(f"{name}: no lossless full pass in the received stream after {attempts} attempts")


def decode(path, off, n, w, h):
    """Кадри BGR прийнятого потоку з номера off, n штук."""
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                            stdout=subprocess.PIPE)
    size = w * h * 3
    try:
        for i in range(off + n):
            buf = proc.stdout.read(size)
            if len(buf) < size:
                raise RuntimeError(f"{path}: stream ended at frame {i}")
            if i >= off:
                yield np.frombuffer(buf, np.uint8).reshape(h, w, 3).copy()
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


def stream_case(server, name, codec, frames_iter):
    """frames_iter: (t, frame, H_t). Повертає (ітератор (t, кадр із потоку, H_t), базові кадри, інфо)."""
    meta, size = [], None

    def frames():
        nonlocal size
        for t, fr, H in frames_iter:
            meta.append((t, H))
            size = fr.shape[1], fr.shape[0]
            yield fr

    enc = os.path.join(server.dir, name + ".mkv")
    encode(frames(), codec, enc)
    rec, off, info = receive(server, name, codec, len(meta))
    keys = {k - off for k in _iframes(rec) if 0 <= k - off < len(meta)}
    info["n_iframes"] = len(keys)

    def items():
        try:
            for (t, H), fr in zip(meta, decode(rec, off, len(meta), *size)):
                yield t, fr, H
        finally:
            for p in (enc, rec):
                if os.path.exists(p):
                    os.remove(p)

    return items(), keys, info


def find_mediamtx(root):
    for p in (os.environ.get("MEDIAMTX"), os.path.join(root, "mediamtx"), shutil.which("mediamtx")):
        if p and os.path.isfile(p):
            return p
    raise FileNotFoundError("mediamtx not found (set MEDIAMTX)")
