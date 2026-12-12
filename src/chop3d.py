"""Knife-chop reveal: a slab on a cutting board is chopped by a knife, one straight
cut at a time, slow then fast. Every cut doubles the detail until the hidden
picture shows as a 128 x 128 block mosaic. Rendered with Blender (bpy, Cycles CPU).

  python chop3d.py IMAGE FRAMES_DIR [--start A --end B] [--scale 0.667] [--samples 8]

Writes PNG frames plus timeline.json (labels per frame, cut times) for assemble.py.
"""
import argparse
import json
import math
import os
import sys
import time
import wave

import numpy as np

FPS = 30
W, H = 1080, 1920
G = 128                       # final grid: G x G blocks
SLAB_H = 0.34
SR = 44100
# seconds between cuts at each level (level 1 = first halving). Slow, then fast.
INTERVALS = [1.0, 0.7, 0.45, 0.26, 0.15, 0.08, 0.045]
LEAD = 0.4                    # first cut lands this soon, so something moves in the first second


def cut_list():
    """254 straight cuts: per level, a sweep of column cuts then a sweep of row cuts."""
    cuts, t = [], LEAD
    for lvl, dt in enumerate(INTERVALS, 1):
        step = G >> lvl
        for axis in (0, 1):                                   # 0 = column cut, 1 = row cut
            for idx in range(step, G, 2 * step):
                cuts.append((t, axis, idx, lvl))
                t += dt
    return cuts


def load_grid(path):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    s = min(im.size)
    l, tp = (im.width - s) // 2, (im.height - s) // 2
    im = im.crop((l, tp, l + s, tp + s)).resize((G * 4, G * 4), Image.LANCZOS)
    a = np.asarray(im, dtype=np.float64).reshape(G, 4, G, 4, 3).mean(axis=(1, 3))
    return a                                                  # G x G x 3, sRGB 0..255


def srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


class Slab:
    def __init__(self, grid, cuts):
        self.cuts = cuts
        self.integral = np.pad(grid, ((1, 0), (1, 0), (0, 0))).cumsum(0).cumsum(1)

    def state(self, t):
        bounds = []
        for axis in (0, 1):
            b = {0: -1e9, G: -1e9}
            for (tc, ax, idx, _) in self.cuts:
                if ax == axis and tc <= t:
                    b[idx] = tc
            keys = sorted(b)
            bounds.append((np.array(keys), np.array([b[k] for k in keys])))
        return bounds

    def counts(self, t):
        (cb, _), (rb, _) = self.state(t)
        n = sum(1 for c in self.cuts if c[0] <= t)
        return n, (len(cb) - 1) * (len(rb) - 1)

    def cells(self, t):
        (cb, ct), (rb, rt) = self.state(t)

        def spans(keys, times):
            lo, hi = keys[:-1] / G * 2 - 1, keys[1:] / G * 2 - 1
            w = hi - lo
            gap = lambda tc: 0.0055 * np.clip((t - tc) / 0.10, 0, 1) * (tc > -1e8)
            gl = np.minimum(gap(times[:-1]), 0.12 * w)
            gr = np.minimum(gap(times[1:]), 0.12 * w)
            last = np.maximum(times[:-1], times[1:])
            return lo + gl, hi - gr, last

        x0, x1, tx = spans(cb, ct)
        yl, yh, ty = spans(rb, rt)                              # in "row" space, top row first
        y1, y0 = -yl, -yh                                       # flip: row 0 is the far edge (+y)
        S = self.integral
        tot = (S[rb[1:]][:, cb[1:]] - S[rb[:-1]][:, cb[1:]] - S[rb[1:]][:, cb[:-1]] + S[rb[:-1]][:, cb[:-1]])
        area = (rb[1:] - rb[:-1])[:, None] * (cb[1:] - cb[:-1])[None, :]
        col = srgb_to_linear(tot / area[:, :, None])
        X0, Y0 = np.meshgrid(x0, y0); X1, Y1 = np.meshgrid(x1, y1)
        tau = t - np.maximum(*np.meshgrid(tx, ty))
        pop = np.where(tau < 1e8, 0.05 * np.exp(-9 * np.clip(tau, 0, 50)) * np.sin(22 * np.clip(tau, 0, 50)), 0)
        hgt = SLAB_H * (1 + pop)
        return X0.ravel(), X1.ravel(), Y0.ravel(), Y1.ravel(), hgt.ravel(), col.reshape(-1, 3)


def block_mesh(bpy, x0, x1, y0, y1, h, col):
    """Blocks with a small chamfer: coloured top, dark sides."""
    m = len(x0)
    b = np.minimum(0.02, 0.18 * np.minimum(x1 - x0, y1 - y0))
    v = np.empty((m, 12, 3))
    for i, (xa, ya, sx, sy) in enumerate(((x0, y0, 1, 1), (x1, y0, -1, 1), (x1, y1, -1, -1), (x0, y1, 1, -1))):
        v[:, i] = np.stack([xa, ya, np.zeros(m)], 1)
        v[:, i + 4] = np.stack([xa, ya, h - b], 1)
        v[:, i + 8] = np.stack([xa + sx * b, ya + sy * b, h], 1)
    quads = [[8, 9, 10, 11]]
    for i in range(4):
        j = (i + 1) % 4
        quads.append([i, j, j + 4, i + 4])                     # side
        quads.append([i + 4, j + 4, j + 8, i + 8])             # chamfer
    quads = np.array(quads)
    idx = (np.arange(m)[:, None, None] * 12 + quads[None]).reshape(-1)
    mesh = bpy.data.meshes.new("blocks")
    mesh.vertices.add(m * 12)
    mesh.vertices.foreach_set("co", v.reshape(-1))
    mesh.loops.add(len(idx))
    mesh.loops.foreach_set("vertex_index", idx)
    mesh.polygons.add(m * 9)
    mesh.polygons.foreach_set("loop_start", np.arange(0, len(idx), 4))
    mesh.update(calc_edges=True)
    mesh.shade_flat()
    rgba = np.ones((m, 9, 4, 4))
    side = col * 0.07 + 0.008                                   # dark sides, slightly tinted
    rgba[:, 0, :, :3] = col[:, None, :]
    rgba[:, 1::2, :, :3] = side[:, None, None, :]
    rgba[:, 2::2, :, :3] = (col * 0.85)[:, None, None, :]
    att = mesh.color_attributes.new("Col", "FLOAT_COLOR", "CORNER")
    att.data.foreach_set("color", rgba.reshape(-1))
    return mesh


def knife_pose(cuts, t):
    """(x, y, z, angle). Blade lies along local Y; angle 0 = column cut, -90 deg = row cut."""
    def target(c):
        tc, axis, idx, _ = c
        p = idx / G * 2 - 1
        return (p, 0.0, 0.0) if axis == 0 else (0.0, -p, -math.pi / 2)
    n = next((i for i, c in enumerate(cuts) if c[0] > t), None)
    if n == 0:                                                   # coming down for the first cut
        u = max(0.0, 1 - (cuts[0][0] - t) / 0.45)
        x, y, a = target(cuts[0])
        return x, y, 0.75 * (1 - u) ** 2, a
    if n is None:                                                # done: lift away
        u = min(1.0, (t - cuts[-1][0]) / 0.7)
        x, y, a = target(cuts[-1])
        return x - 2.2 * u * u, y, 2.6 * u * u, a
    p, c = cuts[n - 1], cuts[n]
    u = (t - p[0]) / (c[0] - p[0])
    s = u * u * (3 - 2 * u)
    (xa, ya, aa), (xb, yb, ab) = target(p), target(c)
    lift = 0.75 if p[1] != c[1] else min(0.5, max(0.07, 0.7 * (c[0] - p[0])))
    return xa + (xb - xa) * s, ya + (yb - ya) * s, lift * math.sin(math.pi * u) ** 0.8, aa + (ab - aa) * s


def simple_mesh(bpy, name, verts, faces):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    mesh.shade_flat()
    return mesh


def build_scene(bpy, scale, samples):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    try:
        sc.cycles.denoising_quality = "FAST"
        sc.cycles.denoising_prefilter = "FAST"
    except Exception:
        pass
    sc.cycles.max_bounces = 2
    sc.cycles.diffuse_bounces = 1
    sc.cycles.glossy_bounces = 2
    sc.cycles.caustics_reflective = False
    sc.cycles.caustics_refractive = False
    sc.render.resolution_x, sc.render.resolution_y = W, H
    sc.render.resolution_percentage = int(scale * 100)
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.view_settings.view_transform = "Standard"

    world = bpy.data.worlds.new("w"); sc.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (1.0, 0.93, 0.85, 1); bg.inputs[1].default_value = 0.4

    def light(name, loc, size, power, color=(1, 1, 1)):
        ld = bpy.data.lights.new(name, "AREA"); ld.size = size; ld.energy = power; ld.color = color
        ob = bpy.data.objects.new(name, ld); sc.collection.objects.link(ob)
        ob.location = loc
        d = -np.array(loc, float); d /= np.linalg.norm(d)
        ob.rotation_euler = (math.acos(-d[2]), 0, math.atan2(d[0], -d[1]))
    light("key", (-2.4, -1.6, 4.6), 3.5, 620, (1.0, 0.96, 0.9))
    light("fill", (3.0, -2.5, 2.5), 3.0, 140, (0.9, 0.95, 1.0))

    def material(name, color, rough, metal=0.0, spec=0.5):
        m = bpy.data.materials.new(name); m.use_nodes = True
        b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Specular IOR Level"].default_value = spec
        b.inputs["Base Color"].default_value = (*color, 1)
        b.inputs["Roughness"].default_value = rough
        b.inputs["Metallic"].default_value = metal
        return m

    blocks_m = bpy.data.materials.new("blocks"); blocks_m.use_nodes = True
    nt = blocks_m.node_tree
    vc = nt.nodes.new("ShaderNodeVertexColor"); vc.layer_name = "Col"
    pb = nt.nodes["Principled BSDF"]; pb.inputs["Roughness"].default_value = 0.5
    nt.links.new(vc.outputs["Color"], pb.inputs["Base Color"])

    # cutting board with a procedural wood grain
    wood = bpy.data.materials.new("wood"); wood.use_nodes = True
    wt = wood.node_tree; wb = wt.nodes["Principled BSDF"]; wb.inputs["Roughness"].default_value = 0.55
    tc = wt.nodes.new("ShaderNodeTexCoord"); mp = wt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (0.35, 5.0, 1.0); mp.inputs["Rotation"].default_value = (0, 0, 0.12)
    noise = wt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 3.0; noise.inputs["Detail"].default_value = 6.0
    ramp = wt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.35; ramp.color_ramp.elements[0].color = (0.50, 0.33, 0.17, 1)
    ramp.color_ramp.elements[1].position = 0.70; ramp.color_ramp.elements[1].color = (0.80, 0.62, 0.40, 1)
    wt.links.new(tc.outputs["Object"], mp.inputs["Vector"]); wt.links.new(mp.outputs["Vector"], noise.inputs["Vector"])
    wt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"]); wt.links.new(ramp.outputs["Color"], wb.inputs["Base Color"])

    def box(name, x0, x1, y0, y1, z0, z1, mat):
        v = [(x, y, z) for z in (z0, z1) for (x, y) in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
        f = [(4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        ob = bpy.data.objects.new(name, simple_mesh(bpy, name, v, f)); ob.data.materials.append(mat)
        sc.collection.objects.link(ob)
        return ob
    box("table", -40, 40, -40, 40, -0.4, -0.14, material("table", (0.03, 0.026, 0.024), 0.8, spec=0.15))
    box("board", -1.75, 1.75, -1.75, 1.75, -0.14, 0.0, wood)

    # knife: wedge blade along local Y, handle on the -Y end, cutting edge at z = 0
    bt, bh, ya, yb = 0.011, 0.40, -1.30, 1.42
    bv = [(-bt, ya, bh), (bt, ya, bh), (0, ya, 0), (-bt, yb - 0.35, bh), (bt, yb - 0.35, bh), (0, yb, 0.02)]
    bf = [(0, 2, 1), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)]
    blade = bpy.data.objects.new("blade", simple_mesh(bpy, "blade", bv, bf))
    blade.data.materials.append(material("steel", (0.78, 0.79, 0.80), 0.28, 1.0))
    handle = box("handle", -0.035, 0.035, ya - 0.72, ya, 0.14, 0.34, material("handle", (0.012, 0.01, 0.009), 0.7, spec=0.15))
    knife = bpy.data.objects.new("knife", None); sc.collection.objects.link(knife)
    sc.collection.objects.link(blade)
    blade.parent = knife; handle.parent = knife

    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam)
    cam.data.sensor_fit = "HORIZONTAL"; cam.data.lens = 50; cam.data.sensor_width = 36
    sc.camera = cam
    slab = bpy.data.objects.new("slab", bpy.data.meshes.new("empty")); sc.collection.objects.link(slab)
    return sc, cam, slab, knife, blocks_m


def smooth(p):
    p = min(1.0, max(0.0, p))
    return p * p * (3 - 2 * p)


def timeline(cuts):
    t_last = cuts[-1][0]
    t_reveal = t_last + 0.5
    move, hold = 1.3, 2.6
    return t_last, t_reveal, move, t_reveal + move + hold


def make_chop_audio(cuts, t_reveal, duration, path):
    rng = np.random.default_rng(7)
    a = np.zeros(int(duration * SR) + SR, dtype=np.float32)
    for (t, axis, idx, lvl) in cuts:
        dt = INTERVALS[lvl - 1]
        dur = min(0.11, max(0.03, dt * 0.9))
        m = int(dur * SR)
        tt = np.arange(m) / SR
        thud = np.sin(2 * np.pi * (95 + 14 * lvl) * tt) * np.exp(-tt / (dur / 3.5))       # knife into board
        click = rng.standard_normal(m) * np.exp(-tt / 0.004)                                # blade contact
        click = np.convolve(click, np.ones(4) / 4, "same")
        vol = min(1.0, 0.45 + 0.6 * dt)
        i0 = int(t * SR)
        a[i0:i0 + m] += (0.9 * thud + 0.55 * click) * vol
    m = int(2.5 * SR)
    tt = np.arange(m) / SR
    chord = sum(np.sin(2 * np.pi * f * tt) for f in (523.25, 659.25, 783.99, 1046.5))
    i0 = int(t_reveal * SR)
    a[i0:i0 + m] += (chord * np.exp(-tt / 0.7) * 0.2).astype(np.float32)
    a = np.tanh(a[:int(duration * SR)] * 1.3) * 0.88
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((a * 32767).astype(np.int16).tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image"); ap.add_argument("frames")
    ap.add_argument("--start", type=int, default=0); ap.add_argument("--end", type=int, default=-1)
    ap.add_argument("--scale", type=float, default=0.667); ap.add_argument("--samples", type=int, default=8)
    a = ap.parse_args()
    import bpy
    from mathutils import Matrix, Vector

    os.makedirs(a.frames, exist_ok=True)
    cuts = cut_list()
    slab_state = Slab(load_grid(a.image), cuts)
    t_last, t_reveal, move, duration = timeline(cuts)
    frames = int(round(duration * FPS))
    rendered = int(math.ceil((t_reveal + move) * FPS)) + 1
    labels = []
    for f in range(frames):
        n, px = slab_state.counts(f / FPS)
        labels.append([f"{n} CUT" + ("" if n == 1 else "S"), f"{px:,} PIXEL" + ("" if px == 1 else "S")])
    with open(os.path.join(a.frames, "timeline.json"), "w") as fh:
        json.dump({"fps": FPS, "frames": frames, "duration": duration, "t_reveal": t_reveal, "rendered": rendered,
                   "labels": labels, "audio": "chop", "cuts": [list(c) for c in cuts]}, fh)

    sc, cam, slab, knife, blocks_m = build_scene(bpy, a.scale, a.samples)
    end = min(frames, rendered) if a.end < 0 else min(a.end, frames, rendered)
    for f in range(a.start, end):
        path = os.path.join(a.frames, f"f{f:05d}.png")
        if os.path.exists(path):
            continue
        t = f / FPS
        old = slab.data
        slab.data = block_mesh(bpy, *slab_state.cells(t))
        slab.data.materials.append(blocks_m)
        bpy.data.meshes.remove(old)
        x, y, z, ang = knife_pose(cuts, t)
        knife.location = (x, y, z); knife.rotation_euler = (0, 0, ang)

        p = min(1.0, t / t_last)
        r = smooth((t - t_reveal) / move)                        # final move: closer and more overhead
        tilt = math.radians(40 - 4 * p) * (1 - r) + math.radians(17) * r
        az = math.radians(-13 + 22 * p) * (1 - r)
        dist = (4.35 - 0.35 * p) * (1 - r) + 3.45 * r
        rot = Matrix.Rotation(az, 4, "Z") @ Matrix.Rotation(tilt, 4, "X")
        loc = rot @ Vector((0, 0, dist)) + Vector((0, 0.05, SLAB_H))
        cam.matrix_world = Matrix.Translation(loc) @ rot
        sc.render.filepath = path
        t0 = time.time()
        bpy.ops.render.render(write_still=True)
        print(f"FRAME {f} {time.time() - t0:.1f}s", flush=True)
    print("done", a.start, end)


if __name__ == "__main__":
    main()
