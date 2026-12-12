"""Break a short video file down into the things that decide retention.

  python analyze.py VIDEO [OUT_DIR]

Writes OUT_DIR/report.json, hook.jpg (first 3 s at 4 frames a second),
sheet.jpg (one frame a second) and end.jpg (last 3 s). The numbers cover pacing
and sound; the sheets are for reading the hook, on-screen text and payoff.
Input is a local file (a screen recording or an export), not a link.
"""
import json
import os
import subprocess
import sys

import numpy as np

SR = 22050


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def probe(path):
    r = run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path])
    d = json.loads(r.stdout)
    v = next(s for s in d["streams"] if s["codec_type"] == "video")
    num, den = v["avg_frame_rate"].split("/")
    return {"duration": float(d["format"]["duration"]), "width": v["width"], "height": v["height"],
            "fps": round(float(num) / max(1.0, float(den)), 2),
            "has_audio": any(s["codec_type"] == "audio" for s in d["streams"])}


def gray_frames(path, fps=10, w=90, h=160):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"fps={fps},scale={w}:{h},format=gray",
                        "-f", "rawvideo", "-"], capture_output=True)
    a = np.frombuffer(r.stdout, dtype=np.uint8)
    return a[: len(a) // (w * h) * w * h].reshape(-1, h, w).astype(np.float32)


def audio(path):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
                       capture_output=True)
    return np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def sheet(path, out, start, dur, fps, cols, width=180):
    n = max(1, int(round(dur * fps)))
    rows = -(-n // cols)
    run(["ffmpeg", "-y", "-v", "error", "-ss", f"{max(0, start):.2f}", "-t", f"{dur:.2f}", "-i", path,
         "-vf", f"fps={fps},scale={width}:-2,tile={cols}x{rows}", "-frames:v", "1", "-q:v", "3", out])


def analyze(path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    info = probe(path)
    dur = info["duration"]
    rep = {"file": os.path.basename(path), **info}

    # --- picture: how much changes, where the hard cuts are, how the end behaves
    fps = 10
    g = gray_frames(path, fps)
    diff = np.abs(np.diff(g, axis=0)).mean(axis=(1, 2))            # change between frames, 0..255
    cuts = [round((i + 1) / fps, 1) for i in np.nonzero(diff > max(18.0, diff.mean() + 4 * diff.std()))[0]]
    cuts = [c for i, c in enumerate(cuts) if i == 0 or c - cuts[i - 1] > 0.3]
    per_sec = [round(float(diff[s * fps:(s + 1) * fps].mean()), 2) for s in range(int(len(diff) / fps))]
    thirds = np.array_split(diff, 3)
    still = diff < 0.6
    hold = 0
    for v in still[::-1]:
        if not v:
            break
        hold += 1
    rep["picture"] = {
        "hard_cuts": len(cuts), "cut_times": cuts[:60],
        "avg_shot_seconds": round(dur / (len(cuts) + 1), 2),
        "motion_per_second": per_sec,
        "motion_first_third": round(float(thirds[0].mean()), 2),
        "motion_middle_third": round(float(thirds[1].mean()), 2),
        "motion_last_third": round(float(thirds[2].mean()), 2),
        "biggest_change_at": round(float((np.argmax(diff) + 1) / fps), 1),
        "still_hold_at_end_seconds": round(hold / fps, 1),
        "first_vs_last_frame_difference": round(float(np.abs(g[0] - g[-1]).mean()), 1),   # low = loops cleanly
        "first_frame_brightness": round(float(g[0].mean()), 1),
        "change_in_first_second": round(float(diff[:fps].mean()), 2),
    }

    # --- sound: loudness over time, hits, rough tempo
    if info["has_audio"]:
        a = audio(path)
        hop = SR // 20                                               # 50 ms
        n = len(a) // hop
        rms = np.sqrt((a[: n * hop].reshape(n, hop) ** 2).mean(axis=1) + 1e-12)
        db = 20 * np.log10(rms + 1e-6)
        rise = np.maximum(0, np.diff(rms, prepend=rms[0]))
        thr = rise.mean() + 2.5 * rise.std()
        hits = [round(i * hop / SR, 2) for i in range(1, n - 1)
                if rise[i] > thr and rise[i] >= rise[i - 1] and rise[i] >= rise[i + 1]]
        tempo = None
        if n > 200:
            x = rise - rise.mean()
            ac = np.correlate(x, x, "full")[n - 1:]
            lo, hi = int(20 * 60 / 180), int(20 * 60 / 60)           # 60..180 beats a minute
            lag = lo + int(np.argmax(ac[lo:hi]))
            if ac[lag] > 0.15 * ac[0]:
                tempo = round(60 * 20 / lag)
        # loudness of each second from its average power, so short hits in a quiet second still count
        sec = [round(float(10 * np.log10((rms[s * 20:(s + 1) * 20] ** 2).mean() + 1e-12)), 1) for s in range(n // 20)]
        rep["sound"] = {
            "loudness_db_per_second": sec,
            "silent_seconds": sum(1 for v in sec if v < -50),
            "hits": len(hits), "hit_times": hits[:80],
            "hits_per_second_first_half": round(sum(h < dur / 2 for h in hits) / (dur / 2), 2),
            "hits_per_second_second_half": round(sum(h >= dur / 2 for h in hits) / (dur / 2), 2),
            "loudest_moment_at": round(float(np.argmax(rms) * hop / SR), 1),
            "tempo_bpm_guess": tempo,
        }
        if cuts and hits:                                            # are picture cuts placed on sound hits?
            near = sum(min(abs(c - h) for h in hits) <= 0.12 for c in cuts)
            rep["sound"]["cuts_on_a_hit_percent"] = round(100 * near / len(cuts))

    sheet(path, os.path.join(out_dir, "hook.jpg"), 0, min(3, dur), 4, 6, 240)
    sheet(path, os.path.join(out_dir, "sheet.jpg"), 0, dur, 1, 10)
    sheet(path, os.path.join(out_dir, "end.jpg"), dur - min(3, dur), min(3, dur), 4, 6, 240)
    with open(os.path.join(out_dir, "report.json"), "w") as fh:
        json.dump(rep, fh, indent=1)
    return rep


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    if sys.argv[1].startswith(("http://", "https://")):
        sys.exit("This takes a video file, not a link. Save or screen-record the video and pass the file.")
    src = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(src)[0] + "_analysis"
    r = analyze(src, out)
    print(json.dumps({k: v for k, v in r.items() if k not in ("picture", "sound")}))
    p = r["picture"]
    print({k: p[k] for k in p if k not in ("motion_per_second", "cut_times")})
    if "sound" in r:
        s = r["sound"]
        print({k: s[k] for k in s if k not in ("loudness_db_per_second", "hit_times")})
    print("wrote", out)
