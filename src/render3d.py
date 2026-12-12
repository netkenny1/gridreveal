"""3D version of the grid-cut reveal, rendered with Blender (bpy module, Cycles on CPU).

The picture is a slab of coloured blocks. Each cut splits one block into four,
the new blocks pop up and settle, cuts go slow then fast, and at the end the
blocks flatten, the camera swings overhead and the real picture appears.

  python render3d.py IMAGE FRAMES_DIR [--start A --end B] [--scale 1.0] [--samples 24]

Writes PNG frames plus timeline.json (counts per frame, cut times) for assemble.py.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gridreveal import FPS, MIN_CELL, N, Quad, load_square, schedule  # noqa: E402

W, H = 1080, 1920
FLAT_H = 0.05


def srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


class Timeline:
    """Every cell that ever exists, with the time it appears and the time it is cut."""

    def __init__(self, img, cut_seconds, lead, max_cuts):
        q = Quad(img)
        levels = int(math.log2(N // MIN_CELL))
        cuts = min(max_cuts, (4 ** levels - 1) // 3)
        self.times = schedule(cut_seconds, cuts) + lead
        xs, ys, ss, cols, birth, death, parent = [0], [0], [N], [q.canvas[0, 0].copy()], [-1.0], [np.inf], [-1]
        index = {(0, 0, N): 0}
        self.cut_cells = []
        for t in self.times:
            x, y, s = q.split()
            p = index.pop((x, y, s))
            death[p] = t
            self.cut_cells.append(p)
            h = s // 2
            for dx, dy in ((0, 0), (h, 0), (0, h), (h, h)):
                index[(x + dx, y + dy, h)] = len(xs)
                xs.append(x + dx); ys.append(y + dy); ss.append(h)
                cols.append(q.canvas[y + dy, x + dx].copy())
                birth.append(t); death.append(np.inf); parent.append(p)
        self.x = np.array(xs, float); self.y = np.array(ys, float); self.s = np.array(ss, float)
        self.col = np.array(cols, float)
        self.birth = np.array(birth); self.death = np.array(death); self.parent = np.array(parent)
        lum = (self.col * [0.2126, 0.7152, 0.0722]).sum(1) / 255.0
        self.h = 0.05 + 0.17 * lum
        self.h0 = np.where(self.parent >= 0, self.h[self.parent], self.h)
        self.side = self.s / N * 2.0                      # world size (picture is 2 wide)
        self.gap = np.minimum(0.0045, 0.06 * self.side)
        self.lin = srgb_to_linear(self.col)
        gaps = np.diff(self.times, append=self.times[-1])
        self.slow = gaps > 1 / 12                         # cuts slow enough to show a blade

    def cells_at(self, t, flat):
        a = np.nonzero((self.birth <= t) & (self.death > t))[0]
        tau = np.maximum(0.0, t - self.birth[a])
        bump = np.minimum(0.07, 0.35 * self.side[a]) * (self.parent[a] >= 0)
        spring = np.exp(-7.0 * tau) * np.cos(16.0 * tau)
        h = self.h[a] + (self.h0[a] - self.h[a]) * spring + bump * np.exp(-7.0 * tau) * np.sin(16.0 * tau)
        g = self.gap[a] * np.minimum(1.0, tau / 0.12)
        h = h * (1 - flat) + FLAT_H * flat
        g = g * (1 - flat)
        x0 = self.x[a] / N * 2 - 1 + g
        x1 = (self.x[a] + self.s[a]) / N * 2 - 1 - g
        y1 = 1 - self.y[a] / N * 2 - g
        y0 = 1 - (self.y[a] + self.s[a]) / N * 2 + g
        return x0, x1, y0, y1, np.zeros_like(h), np.maximum(h, 0.004), self.lin[a]

    def blades_at(self, t):
        """Glowing cross that sweeps over a block just before it is cut (slow cuts only)."""
        out = []
        for k in np.nonzero(self.slow)[0]:
            ts = self.times[k]
            if ts - 0.24 <= t <= ts + 0.10:
                p = self.cut_cells[k]
                grow = min(1.0, (t - (ts - 0.24)) / 0.22)
                fade = 1.0 if t <= ts else max(0.0, 1 - (t - ts) / 0.10)
                half = self.side[p] / 2 * grow
                wdt = max(0.004, 0.012 * self.side[p]) * fade
                cx = (self.x[p] + self.s[p] / 2) / N * 2 - 1
                cy = 1 - (self.y[p] + self.s[p] / 2) / N * 2
                z = self.h[p] + 0.002
                if wdt > 1e-4:
                    out.append((cx - half, cx + half, cy - wdt, cy + wdt, z, z + 0.006))
                    out.append((cx - wdt, cx + wdt, cy - half, cy + half, z, z + 0.006))
        return out


def box_mesh(bpy, name, x0, x1, y0, y1, z0, z1, colors=None):
    m = len(x0)
    v = np.empty((m, 8, 3))
    for i, (xa, ya) in enumerate(((x0, y0), (x1, y0), (x1, y1), (x0, y1))):
        v[:, i, 0] = xa; v[:, i, 1] = ya; v[:, i, 2] = z0
        v[:, i + 4, 0] = xa; v[:, i + 4, 1] = ya; v[:, i + 4, 2] = z1
    quads = np.array([[4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])
    idx = (np.arange(m)[:, None, None] * 8 + quads[None]).reshape(-1)
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(m * 8)
    mesh.vertices.foreach_set("co", v.reshape(-1))
    mesh.loops.add(len(idx))
    mesh.loops.foreach_set("vertex_index", idx)
    mesh.polygons.add(m * 5)
    mesh.polygons.foreach_set("loop_start", np.arange(0, len(idx), 4))
    mesh.update(calc_edges=True)
    mesh.shade_flat()
    if colors is not None:
        att = mesh.color_attributes.new("Col", "FLOAT_COLOR", "CORNER")
        rgba = np.ones((m, 20, 4))
        rgba[:, :, :3] = colors[:, None, :]
        att.data.foreach_set("color", rgba.reshape(-1))
    return mesh


def build_scene(bpy, image_path, scale, samples, bounces=1):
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
    sc.cycles.max_bounces = bounces
    sc.cycles.diffuse_bounces = bounces
    sc.cycles.glossy_bounces = bounces
    sc.cycles.caustics_reflective = False
    sc.cycles.caustics_refractive = False
    sc.render.resolution_x, sc.render.resolution_y = W, H
    sc.render.resolution_percentage = int(scale * 100)
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.view_settings.view_transform = "Standard"      # so the final picture keeps its true colours
    sc.render.threads_mode = "AUTO"

    world = bpy.data.worlds.new("w"); sc.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.10, 0.13, 0.22, 1); bg.inputs[1].default_value = 0.55

    def light(name, loc, size, power, color=(1, 1, 1)):
        ld = bpy.data.lights.new(name, "AREA"); ld.size = size; ld.energy = power; ld.color = color
        ob = bpy.data.objects.new(name, ld); sc.collection.objects.link(ob)
        ob.location = loc
        d = -np.array(loc, float); d /= np.linalg.norm(d)
        ob.rotation_euler = (math.acos(-d[2]), 0, math.atan2(d[0], -d[1]))
        return ob
    light("key", (-2.6, -2.2, 4.2), 3.0, 1500)
    light("rim", (3.0, 2.6, 2.2), 2.0, 260, (1.0, 0.82, 0.62))

    # blocks material: colour per block; mixes to the real picture (emission) at the reveal
    mat = bpy.data.materials.new("blocks"); mat.use_nodes = True
    nt = mat.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.38
    col = nt.nodes.new("ShaderNodeVertexColor"); col.layer_name = "Col"
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Location"].default_value = (0.5, 0.5, 0); mp.inputs["Scale"].default_value = (0.5, 0.5, 1)
    tex = nt.nodes.new("ShaderNodeTexImage"); tex.extension = "EXTEND"
    tex.image = bpy.data.images.load(image_path)
    em = nt.nodes.new("ShaderNodeEmission")
    mixc = nt.nodes.new("ShaderNodeMix"); mixc.data_type = "RGBA"
    mixs = nt.nodes.new("ShaderNodeMixShader")
    fac = nt.nodes.new("ShaderNodeValue"); fac.name = "reveal"; fac.outputs[0].default_value = 0
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
    nt.links.new(fac.outputs[0], mixc.inputs["Factor"])
    nt.links.new(col.outputs["Color"], mixc.inputs["A"])
    nt.links.new(tex.outputs["Color"], mixc.inputs["B"])
    nt.links.new(mixc.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(tex.outputs["Color"], em.inputs["Color"])
    nt.links.new(fac.outputs[0], mixs.inputs["Fac"])
    nt.links.new(bsdf.outputs[0], mixs.inputs[1])
    nt.links.new(em.outputs[0], mixs.inputs[2])
    nt.links.new(mixs.outputs[0], out.inputs["Surface"])

    glow = bpy.data.materials.new("blade"); glow.use_nodes = True
    g = glow.node_tree; g.nodes.clear()
    go = g.nodes.new("ShaderNodeOutputMaterial"); ge = g.nodes.new("ShaderNodeEmission")
    ge.inputs["Color"].default_value = (1.0, 0.86, 0.55, 1); ge.inputs["Strength"].default_value = 40
    g.links.new(ge.outputs[0], go.inputs["Surface"])

    floor_m = bpy.data.materials.new("floor"); floor_m.use_nodes = True
    fb = floor_m.node_tree.nodes["Principled BSDF"]
    fb.inputs["Base Color"].default_value = (0.012, 0.014, 0.02, 1); fb.inputs["Roughness"].default_value = 0.9
    fm = box_mesh(bpy, "floor", np.array([-30.0]), np.array([30.0]), np.array([-30.0]), np.array([30.0]),
                  np.array([-0.2]), np.array([-0.001]))
    fo = bpy.data.objects.new("floor", fm); fo.data.materials.append(floor_m); sc.collection.objects.link(fo)

    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam)
    cam.data.sensor_fit = "HORIZONTAL"; cam.data.lens = 50; cam.data.sensor_width = 36
    sc.camera = cam

    blocks = bpy.data.objects.new("blocks", bpy.data.meshes.new("empty")); sc.collection.objects.link(blocks)
    blades = bpy.data.objects.new("blades", bpy.data.meshes.new("empty2")); sc.collection.objects.link(blades)
    return sc, cam, blocks, blades, mat, glow, fac


def smooth(p):
    p = min(1.0, max(0.0, p))
    return p * p * (3 - 2 * p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image"); ap.add_argument("frames")
    ap.add_argument("--seconds", type=float, default=28.0)
    ap.add_argument("--cuts", type=int, default=30000)
    ap.add_argument("--start", type=int, default=0); ap.add_argument("--end", type=int, default=-1)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--scale", type=float, default=1.0); ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--bounces", type=int, default=1)
    a = ap.parse_args()
    import bpy
    from mathutils import Matrix, Vector

    os.makedirs(a.frames, exist_ok=True)
    img = load_square(a.image)
    sq = os.path.join(a.frames, "_square.png")
    from PIL import Image
    Image.fromarray(img.astype(np.uint8)).save(sq)

    lead, settle, fade, hold = 0.8, 1.7, 1.0, 2.8
    tl = Timeline(img, a.seconds, lead, a.cuts)
    t_cut_end = lead + a.seconds
    t_flat = t_cut_end + 0.25            # blocks flatten, camera swings overhead
    t_reveal = t_flat + settle           # real picture fades in
    duration = t_reveal + fade + hold
    frames = int(round(duration * FPS))
    counts = [int(np.searchsorted(tl.times, f / FPS, side="right")) for f in range(frames)]
    with open(os.path.join(a.frames, "timeline.json"), "w") as fh:
        json.dump({"fps": FPS, "frames": frames, "duration": duration, "t_reveal": t_reveal,
                   "t_flat": t_flat, "rendered": int(math.ceil((t_reveal + fade) * FPS)) + 1, "counts": counts, "times": tl.times.tolist()}, fh)

    sc, cam, blocks, blades, mat, glow, fac = build_scene(bpy, sq, a.scale, a.samples, a.bounces)
    if a.threads:
        sc.render.threads_mode = "FIXED"; sc.render.threads = a.threads
    d_top = 1.0 / (0.36 * 1024 / 1080)   # distance where the picture is 1024 px wide, seen from above
    last = int(math.ceil((t_reveal + fade) * FPS)) + 1
    end = min(frames, last) if a.end < 0 else min(a.end, frames, last)
    for f in range(a.start, end, a.step):
        path = os.path.join(a.frames, f"f{f:05d}.png")
        if os.path.exists(path):
            continue
        t = f / FPS
        flat = smooth((t - t_flat) / settle)
        x0, x1, y0, y1, z0, z1, lin = tl.cells_at(t, flat)
        old = blocks.data
        blocks.data = box_mesh(bpy, "b", x0, x1, y0, y1, z0, z1, lin)
        blocks.data.materials.append(mat)
        bpy.data.meshes.remove(old)
        bl = tl.blades_at(t)
        old = blades.data
        if bl:
            arr = np.array(bl)
            blades.data = box_mesh(bpy, "k", arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5])
            blades.data.materials.append(glow)
        else:
            blades.data = bpy.data.meshes.new("none")
        bpy.data.meshes.remove(old)
        fac.outputs[0].default_value = smooth((t - t_reveal) / fade)

        p = min(1.0, t / t_cut_end)
        tilt = math.radians(50 - 12 * p) * (1 - flat)
        az = math.radians(-30 + 46 * p) * (1 - flat)
        dist = (4.5 - 0.6 * p) * (1 - flat) + d_top * flat
        rot = Matrix.Rotation(az, 4, "Z") @ Matrix.Rotation(tilt, 4, "X")   # tilt, then orbit
        loc = rot @ Vector((0, 0, dist)) + Vector((0, 0, FLAT_H))
        cam.matrix_world = Matrix.Translation(loc) @ rot
        sc.render.filepath = path
        t0 = time.time()
        bpy.ops.render.render(write_still=True)
        print(f"FRAME {f} {time.time() - t0:.1f}s", flush=True)
    print("done", a.start, end)


if __name__ == "__main__":
    main()
