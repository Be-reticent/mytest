# -*- coding: utf-8 -*-
"""把两张静态数字孪生压裂井场图各自加工成真正可播放的 GIF 动图。
动态效果：
  1. 沿绿/黄/红/青四色管线流动的发光光包（信号传输）
  2. 地下裂缝网络红色脉冲扩散
  3. 信号节点闪烁
对每张输入图生成同名 .gif。
"""
import sys
import numpy as np
from PIL import Image, ImageDraw

TARGET_W = 820
N_FRAMES = 32
FRAME_MS = 90

INPUTS = [
    (r"d:/agent日常/wutu/数字孪生压裂井场俯视图.png",
     r"d:/agent日常/wutu/数字孪生压裂井场俯视图.gif"),
    (r"d:/agent日常/wutu/数字孪生压裂井场动态监测.png",
     r"d:/agent日常/wutu/数字孪生压裂井场动态监测.gif"),
]


def build(inp, out):
    base = Image.open(inp).convert("RGB")
    ratio = TARGET_W / base.width
    base = base.resize((TARGET_W, int(base.height * ratio)), Image.LANCZOS)
    W, H = base.size
    arr = np.asarray(base).astype(np.int16)
    R, G, B = arr[..., 0], arr[..., 1], arr[..., 2]
    mx = np.maximum(np.maximum(R, G), B)
    sat = mx - np.minimum(np.minimum(R, G), B)

    def col_mask(r_lo, g_lo, b_lo, r_d=None, g_d=None, b_d=None):
        m = (R >= r_lo) & (G >= g_lo) & (B >= b_lo)
        if r_d is not None: m &= (R >= G + r_d)
        if g_d is not None: m &= (G >= R + g_d)
        if b_d is not None: m &= (B >= R + b_d)
        return m & (mx >= 90) & (sat > 45)

    green_mask  = col_mask(0, 110, 0, g_d=35)
    yellow_mask = col_mask(120, 120, 0) & (B < G - 30) & (B < R - 30) & (mx >= 110)
    red_mask    = col_mask(120, 0, 0, r_d=45)
    cyan_mask   = col_mask(0, 100, 100, b_d=30) & (R < G - 25)

    yy = np.arange(H)[:, None]
    fracture_zone = (R > 110) & (R > G + 25) & (R > B + 15) & (mx >= 110) & (yy > H * 0.52)

    print(f"[{inp}] masks:",
          int(green_mask.sum()), int(yellow_mask.sum()),
          int(red_mask.sum()), int(cyan_mask.sum()), "frac:", int(fracture_zone.sum()))

    def axis_proj(mask):
        ys, xs = np.where(mask)
        if len(xs) == 0:
            return None, 0, 1
        if xs.max() - xs.min() >= ys.max() - ys.min():
            return xs.astype(np.float32), float(xs.min()), float(xs.max())
        return ys.astype(np.float32), float(ys.min()), float(ys.max())

    colors = [
        ("green",  green_mask,  (90, 255, 140)),
        ("yellow", yellow_mask, (255, 235, 90)),
        ("red",    red_mask,    (255, 90, 90)),
        ("cyan",   cyan_mask,   (90, 240, 255)),
    ]
    flows = []
    for name, mask, rgb in colors:
        if mask.sum() < 30:
            flows.append(None); continue
        p, pmin, pmax = axis_proj(mask)
        pr = max(1.0, pmax - pmin)
        n = max(3, int(pr / 120))
        flows.append(dict(p=p, pmin=pmin, pr=pr, n=n, half=14, mask=mask, rgb=rgb))

    # 信号节点：从青色 mask 稀疏采样
    nodes = []
    if cyan_mask.sum() > 0:
        cy, cx = np.where(cyan_mask)
        step = max(1, len(cx) // 24)
        nodes = list(zip(cy[::step].tolist(), cx[::step].tolist()))

    frames = []
    for k in range(N_FRAMES):
        frac = k / N_FRAMES
        frame = arr.copy()

        for f in flows:
            if f is None: continue
            p = f["p"]; pr = f["pr"]; n = f["n"]; half = f["half"]
            centers = [(f["pmin"] + (frac * pr + i * pr / n)) % pr + f["pmin"]
                       for i in range(n)]
            d = np.full_like(p, 1e9)
            for c in centers:
                d = np.minimum(d, np.abs(p - c))
            intensity = np.clip(1.0 - d / half, 0, 1) ** 1.5
            I_full = np.zeros((H, W), np.float32)
            I_full[f["mask"]] = intensity
            for ch in range(3):
                layer = frame[..., ch].astype(np.float32)
                layer = layer * (1 - I_full) + f["rgb"][ch] * I_full + I_full * 60
                frame[..., ch] = np.clip(layer, 0, 255).astype(np.int16)

        pulse = 0.5 + 0.5 * np.sin(frac * 2 * np.pi * 2)
        amp = int(45 * pulse)
        frame[..., 0] = np.clip(frame[..., 0] + (fracture_zone * amp), 0, 255)
        frame[..., 1] = np.clip(frame[..., 1] + (fracture_zone * (amp // 4)), 0, 255)

        pil = Image.fromarray(frame.astype(np.uint8))
        dr = ImageDraw.Draw(pil, "RGBA")
        for idx, (ny, nx) in enumerate(nodes):
            blink = 0.5 + 0.5 * np.sin(frac * 2 * np.pi * 3 + idx * 0.9)
            a = int(220 * blink); r = int(3 + 3 * blink)
            dr.ellipse([nx-r, ny-r, nx+r, ny+r], fill=(255, 255, 255, a))
            dr.ellipse([nx-r*2, ny-r*2, nx+r*2, ny+r*2],
                       fill=(120, 240, 255, int(60 * blink)))
        frames.append(pil)

    frames[0].save(out, save_all=True, append_images=frames[1:],
                   duration=FRAME_MS, loop=0, disposal=2, optimize=True)
    print("OK ->", out, "frames", len(frames), "size", frames[0].size)


for inp, out in INPUTS:
    try:
        build(inp, out)
    except Exception as e:
        print("FAIL", inp, e)
