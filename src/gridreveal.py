"""Grid-cut reveal short: a hidden picture is cut into a finer and finer grid,
slow at first then faster, and the real picture is shown at the end.

Usage: python3 gridreveal.py IMAGE OUT.mp4 [--hook TEXT] [--seconds 16]
"""
import argparse
import heapq
import math
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1080, 1920, 30
N = 1024                      # picture area, pixels (power of two so cuts stay clean)
X0, Y0 = (W - N) // 2, 430
BG = (11, 13, 19)
LINE = np.array(BG, dtype=np.float32)
FONT = "/usr/share/fonts/opentype/inter/InterDisplay-Bold.otf"
MIN_CELL = 4                  # smallest cell side in pixels
SR = 44100


def load_square(path):
    im = Image.open(path).convert("RGB")
    s = min(im.size)
    l, t = (im.width - s) // 2, (im.height - s) // 2
    return np.asarray(im.crop((l, t, l + s, t + s)).resize((N, N), Image.LANCZOS), dtype=np.float64)


class Quad:
    """Error-driven quadtree: always cut the cell that hides the most detail."""

    def __init__(self, img):
        pad = ((1, 0), (1, 0), (0, 0))
        self.s1 = np.pad(img, pad).cumsum(0).cumsum(1)
        self.s2 = np.pad(img ** 2, pad).cumsum(0).cumsum(1)
        self.canvas = np.zeros((N, N, 3), dtype=np.float32)
        self.heap = []
        self.count = 0
        self._add(0, 0, N)

    def _stats(self, x, y, s):
        def box(a):
            return a[y + s, x + s] - a[y, x + s] - a[y + s, x] + a[y, x]
        n = s * s
        tot = box(self.s1)
        mean = tot / n
        sse = float((box(self.s2) - tot * tot / n).sum())
        return mean, sse

    def _add(self, x, y, s):
        mean, sse = self._stats(x, y, s)
        self.canvas[y:y + s, x:x + s] = mean
        if s >= 8:                       # thin dark grid line on big enough cells
            self.canvas[y + s - 1, x:x + s] = LINE
            self.canvas[y:y + s, x + s - 1] = LINE
        if s > MIN_CELL:
            heapq.heappush(self.heap, (-sse, x, y, s))

    def split(self):
        if not self.heap:
            return None
        _, x, y, s = heapq.heappop(self.heap)
        h = s // 2
        for dx, dy in ((0, 0), (h, 0), (0, h), (h, h)):
            self._add(x + dx, y + dy, h)
        self.count += 1
        return x, y, s


def schedule(cut_seconds, total):
    """Cut times: about 1.5 cuts a second at the start, growing exponentially."""
    r0 = 1.5
    lo, hi = 1e-3, 5.0
    for _ in range(60):                  # solve r0/k*(e^(kT)-1) = total for k
        k = (lo + hi) / 2
        if r0 / k * (math.exp(k * cut_seconds) - 1) < total:
            lo = k
        else:
            hi = k
    i = np.arange(1, total + 1)
    return np.log(i * k / r0 + 1) / k


def text(draw, xy, s, size, fill=(255, 255, 255), anchor="mm"):
    draw.text(xy, s, font=ImageFont.truetype(FONT, size), fill=fill, anchor=anchor)


def make_audio(times, t_reveal, duration, path):
    a = np.zeros(int(duration * SR) + SR, dtype=np.float32)
    n = len(times)
    for j, t in enumerate(times):
        p = j / n
        # local cut rate decides how loud and short each tick is
        rate = 1.0 / max(1e-4, times[min(j + 1, n - 1)] - t) if j + 1 < n else 1e4
        dur = min(0.05, max(0.004, 0.6 / rate))
        m = int(dur * SR)
        tt = np.arange(m) / SR
        f = 500 + 1900 * p ** 0.5
        tick = np.sin(2 * np.pi * f * tt) * np.exp(-tt / (dur / 4))
        i0 = int(t * SR)
        a[i0:i0 + m] += tick * min(1.0, 3.0 / math.sqrt(max(rate, 1.0))) * 0.8
    m = int(2.5 * SR)
    tt = np.arange(m) / SR
    chord = sum(np.sin(2 * np.pi * f * tt) for f in (523.25, 659.25, 783.99, 1046.5))
    i0 = int(t_reveal * SR)
    a[i0:i0 + m] += (chord * np.exp(-tt / 0.7) * 0.22).astype(np.float32)
    a = a[:int(duration * SR)]
    a = np.tanh(a * 1.4) * 0.85
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((a * 32767).astype(np.int16).tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("out")
    ap.add_argument("--hook", default="Can you guess the picture?")
    ap.add_argument("--seconds", type=float, default=16.0, help="length of the cutting part")
    ap.add_argument("--cuts", type=int, default=30000)
    a = ap.parse_args()

    img = load_square(a.image)
    q = Quad(img)
    lead, fade, hold = 0.6, 1.2, 2.6
    levels = int(math.log2(N // MIN_CELL))
    cuts = min(a.cuts, (4 ** levels - 1) // 3)     # no more cuts than the grid can take
    times = schedule(a.seconds, cuts) + lead
    t_reveal = lead + a.seconds + 0.15
    duration = t_reveal + fade + hold
    frames = int(duration * FPS)

    wav = a.out + ".wav"
    make_audio(times, t_reveal, duration, wav)

    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", wav,
         "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", "-shortest", a.out],
        stdin=subprocess.PIPE)

    base = Image.new("RGB", (W, H), BG)
    final = img.astype(np.float32)
    nxt = 0
    flashes = []                          # (x, y, s, start_time) for slow, visible cuts
    for f in range(frames):
        t = f / FPS
        while nxt < len(times) and times[nxt] <= t:
            cut = q.split()
            gap = times[nxt + 1] - times[nxt] if nxt + 1 < len(times) else 0
            if cut and gap > 1 / 12:      # slow enough to animate the cut itself
                flashes.append((*cut, times[nxt], min(0.35, gap * 0.8)))
            nxt += 1

        pic = q.canvas
        if t >= t_reveal:                 # dissolve the grid into the real picture
            p = min(1.0, (t - t_reveal) / fade)
            p = p * p * (3 - 2 * p)
            pic = pic * (1 - p) + final * p
        frame = base.copy()
        frame.paste(Image.fromarray(np.clip(pic, 0, 255).astype(np.uint8)), (X0, Y0))
        d = ImageDraw.Draw(frame)

        for (x, y, s, ts, dur) in flashes:   # white cut lines that grow from the centre
            p = (t - ts) / dur
            if 0 <= p <= 1.6:
                g = min(1.0, p) * s / 2
                cx, cy = X0 + x + s / 2, Y0 + y + s / 2
                alpha = 1.0 if p < 1 else max(0.0, 1 - (p - 1) / 0.6)
                c = tuple(int(BG[i] + (255 - BG[i]) * alpha) for i in range(3))
                wdt = 6 if s >= 256 else 4
                d.line((cx - g, cy, cx + g, cy), fill=c, width=wdt)
                d.line((cx, cy - g, cx, cy + g), fill=c, width=wdt)

        if t < t_reveal:
            text(d, (W // 2, 270), a.hook, 74)
            text(d, (W // 2, 1560), f"{q.count:,} cuts", 64, fill=(255, 209, 71))
            pieces = 3 * q.count + 1
            text(d, (W // 2, 1640), f"{pieces:,} piece" + ("s" if pieces > 1 else ""), 40, fill=(150, 158, 175))
        else:
            text(d, (W // 2, 270), "Did you get it?", 74)
            text(d, (W // 2, 1560), f"{q.count:,} cuts", 64, fill=(255, 209, 71))
        ff.stdin.write(frame.tobytes())
    ff.stdin.close()
    if ff.wait() != 0:
        sys.exit("ffmpeg failed")
    print(f"{a.out}: {duration:.1f}s, {q.count} cuts")


if __name__ == "__main__":
    main()
