"""Turn rendered frames (render3d.py) into the final 1080x1920 short: upscale,
add the hook text and cut counter, add the sound, encode.

  python assemble.py FRAMES_DIR OUT.mp4 [--hook TEXT] [--end TEXT]
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gridreveal import FONT, make_audio  # noqa: E402

BLACK = FONT.replace("Bold", "Black") if os.path.exists(FONT.replace("Bold", "Black")) else FONT

W, H = 1080, 1920


def label(draw, xy, s, size, fill=(255, 255, 255), font=FONT):
    f = ImageFont.truetype(font, size)
    draw.text(xy, s, font=f, fill=fill, anchor="mm", stroke_width=max(2, size // 18), stroke_fill=(8, 9, 13))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames"); ap.add_argument("out")
    ap.add_argument("--hook", default="Can you guess the picture?")
    ap.add_argument("--end", default="Did you get it?")
    ap.add_argument("--answer", default="", help="shown big at the reveal, e.g. the name of the picture")
    a = ap.parse_args()
    tl = json.load(open(os.path.join(a.frames, "timeline.json")))
    fps, n, t_reveal = tl["fps"], tl["frames"], tl["t_reveal"]

    wav = a.out + ".wav"
    if tl.get("audio") == "chop":
        from chop3d import make_chop_audio
        make_chop_audio([tuple(c) for c in tl["cuts"]], t_reveal, tl["duration"], wav)
    else:
        make_audio(np.array(tl["times"]), t_reveal, tl["duration"], wav)
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-i", wav,
         "-vf", "unsharp=5:5:0.6", "-c:v", "libx264", "-preset", "slow", "-crf", "21", "-maxrate", "6M", "-bufsize", "12M",
         "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart",
         "-shortest", a.out], stdin=subprocess.PIPE)
    last = None
    written = 0
    for f in range(n):
        path = os.path.join(a.frames, f"f{f:05d}.png")
        if os.path.exists(path):
            last = Image.open(path).convert("RGB").resize((W, H), Image.LANCZOS)
        elif f < tl["rendered"] - 1 or last is None:
            print(f"frame {f} missing, stopping early")
            break
        frame = last.copy()
        d = ImageDraw.Draw(frame)
        t = f / fps
        if "labels" in tl:                       # knife-chop layout: caps, two-line hook, counter under the slab
            small, big = tl["labels"][f]
            if t < t_reveal:
                for i, line in enumerate(a.hook.upper().split("|")):
                    label(d, (W // 2, 300 + i * 92), line.strip(), 84, font=BLACK)
            else:
                label(d, (W // 2, 330), (a.answer or a.end).upper(), 104, fill=(255, 209, 71), font=BLACK)
            label(d, (W // 2, 1500), small, 54, font=BLACK)
            label(d, (W // 2, 1590), big, 88, font=BLACK)
            ff.stdin.write(frame.tobytes())
            written += 1
            continue
        count = tl["counts"][f]
        if t < t_reveal:
            label(d, (W // 2, 250), a.hook, 76)
            label(d, (W // 2, 1640), f"{count:,} cuts", 68, fill=(255, 209, 71))
            pieces = 3 * count + 1
            label(d, (W // 2, 1722), f"{pieces:,} piece" + ("s" if pieces > 1 else ""), 42, fill=(170, 178, 195))
        else:
            label(d, (W // 2, 250), a.end, 76)
            label(d, (W // 2, 1640), f"{count:,} cuts", 68, fill=(255, 209, 71))
        ff.stdin.write(frame.tobytes())
        written += 1
    ff.stdin.close()
    if ff.wait() != 0:
        sys.exit("ffmpeg failed")
    os.remove(wav)
    print(f"{a.out}: {written / fps:.1f}s of {tl['duration']:.1f}s")


if __name__ == "__main__":
    main()
