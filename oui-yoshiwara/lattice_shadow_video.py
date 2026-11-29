"""Lay slowly drifting vertical lattice shadows over a video (S3).
usage: python3 lattice_shadow_video.py in.mp4 out.mp4 [px_per_sec] [strength]
"""
import sys, subprocess
import numpy as np
from PIL import Image, ImageFilter

SRC, OUT = sys.argv[1], sys.argv[2]
SPEED = float(sys.argv[3]) if len(sys.argv) > 3 else 40.0
STRENGTH = float(sys.argv[4]) if len(sys.argv) > 4 else 0.45
W, H, FPS = 1920, 1080, 24
rd = subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-i', SRC, '-vf', f'fps={FPS},scale={W}:{H}:flags=lanczos',
                       '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE)
wr = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                       '-c:v', 'libx264', '-preset', 'slow', '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', OUT], stdin=subprocess.PIPE)
x = np.arange(W, dtype=np.float32)[None, :]
period, bar = W * 0.085, W * 0.032
side = np.clip((x - W * 0.25) / (W * 0.3), 0, 1) * np.clip((W * 0.84 - x) / (W * 0.03), 0, 1)
i = 0
while True:
    buf = rd.stdout.read(W * H * 3)
    if len(buf) < W * H * 3:
        break
    A = np.frombuffer(buf, np.uint8).reshape(H, W, 3).astype(np.float32) / 255
    pos = np.mod(x + SPEED * i / FPS, period)
    band = ((pos > (period - bar) / 2) & (pos < (period + bar) / 2)).astype(np.float32)
    band = np.asarray(Image.fromarray((np.repeat(band, H, 0) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(W * 0.006))).astype(np.float32) / 255
    lit = np.clip((A.mean(axis=2) - 0.35) / 0.35, 0, 1)
    sh = band * lit * side * STRENGTH
    out = A * (1 - sh[..., None] * np.array([1.0, 1.05, 1.15]))
    wr.stdin.write((np.clip(out, 0, 1) * 255).astype(np.uint8).tobytes())
    i += 1
wr.stdin.close(); wr.wait(); rd.kill()
print('done', i)
