"""Номери базових (I-) кадрів відеопотоку H.264: з файлу (прапорці пакетів) або з кадрів (кодування x264)."""
import subprocess
import tempfile

X264_MODES = {
    "gop30": "keyint=30:min-keyint=30:scenecut=0",   # сталий інтервал, як у типових камер
    "scenecut": "keyint=250:scenecut=40",            # типові налаштування x264: новий базовий за зміною сцени
}


def _keys_from_packets(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                          "-show_entries", "packet=pts,flags", "-of", "csv=p=0", path],
                         capture_output=True, text=True, check=True).stdout.split()
    pk = []
    for line in out:
        pts, _, flags = line.partition(",")
        if pts.lstrip("-").isdigit():
            pk.append((int(pts), "K" in flags))
    rank = {p: i for i, p in enumerate(sorted(p for p, _ in pk))}
    return {rank[p] for p, key in pk if key}


def codec_keys_from_file(path):
    """Номери кадрів (порядок показу), що є базовими кадрами потоку; без декодування."""
    return _keys_from_packets(path)


def codec_keys_from_pict(path):
    """Номери кадрів (порядок показу) з типом I за декодером; працює й для сирого потоку без міток часу."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                          "-show_entries", "frame=pict_type", "-of", "csv=p=0", path],
                         capture_output=True, text=True, check=True).stdout.split()
    return {i for i, t in enumerate(out) if t.strip(",") == "I"}


def codec_keys_from_frames(frames, mode):
    """Кодує кадри (ітератор BGR uint8 однакового розміру) x264 і повертає номери базових кадрів."""
    it = iter(frames)
    first = next(it)
    h, w = first.shape[:2]
    with tempfile.NamedTemporaryFile(suffix=".mp4") as tmp:
        proc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                 "-s", f"{w}x{h}", "-r", "30", "-i", "-", "-c:v", "libx264",
                                 "-preset", "veryfast", "-x264-params", X264_MODES[mode],
                                 "-pix_fmt", "yuv420p", tmp.name], stdin=subprocess.PIPE)
        proc.stdin.write(first.tobytes())
        for fr in it:
            proc.stdin.write(fr.tobytes())
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("ffmpeg failed")
        return _keys_from_packets(tmp.name)
