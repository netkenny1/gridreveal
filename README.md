# gridreveal

Generates "guess the picture" shorts: a hidden picture is cut into a finer and finer
grid, slow then fast, and the real picture is revealed at the end.

| File | What it does |
|---|---|
| `src/gridreveal.py` | 2D version, renders a finished 20 s video in about 15 s. Also holds the shared cut logic and the sound. |
| `src/render3d.py` | 3D version in Blender (the `bpy` module, Cycles on CPU). Writes PNG frames and `timeline.json`. About 80 minutes for a 35 s video on 4 cores. |
| `src/assemble.py` | Upscales the 3D frames to 1080x1920, adds the text, counter and sound, encodes the mp4. |
| `src/analyze.py` | Breaks a video file down for study: cuts, motion per second, sound hits, end hold, loop check, plus frame sheets of the hook, the whole video and the ending. Takes a file, not a link. |
| `src/post.py` | Posts a finished video through the Zernio API. `--dry` posts nothing. |

## Setup

```
python3 -m venv .venv && .venv/bin/pip install bpy numpy pillow    # bpy needs Python 3.13
```

ffmpeg must be on the path.

## Run

```
python3 src/gridreveal.py images/starry_night.jpg out/test.mp4                      # 2D
.venv/bin/python src/render3d.py images/starry_night.jpg out/frames --scale 0.667 --samples 8
.venv/bin/python src/assemble.py out/frames out/video.mp4
python3 src/post.py out/video.mp4 "caption" --only instagram --dry
```

`render3d.py` skips frames that already exist, so an interrupted render can be restarted.

`images/starry_night.jpg` is Van Gogh's The Starry Night (public domain), used as a test picture.
