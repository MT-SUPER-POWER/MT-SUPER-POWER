"""Generate the seamless looping pixel-art Bayer-dithered shader banner GIF.

Usage:
    python scripts/generate_banner.py

Dependencies:
    numpy, pillow
"""

import math
from pathlib import Path
import numpy as np
from PIL import Image

W, H = 240, 48
SCALE = 4
N_FRAMES = 48
FPS = 12

ROOT = Path(__file__).resolve().parent.parent
OUT_GIF = ROOT / "assets" / "banner-pixel-shader.gif"

# Restrained twilight-obsidian -> deep-slate -> pine-teal -> soft-jade pixel palette
PALETTE = np.array([
    [11, 15, 23],    # 0: deep obsidian
    [14, 21, 32],    # 1: midnight slate
    [18, 30, 46],    # 2: twilight indigo-slate
    [22, 43, 58],    # 3: deep slate-teal
    [28, 60, 72],    # 4: muted pine-teal
    [38, 82, 86],    # 5: calm seafoam-teal
    [54, 110, 106],  # 6: restrained luminous jade
    [92, 146, 134],  # 7: soft pale jade highlight
], dtype=np.uint8)

# 4x4 Bayer ordered dithering matrix normalized to [-0.5, 0.5)
BAYER_4X4 = (np.array([
    [ 0,  8,  2, 10],
    [12,  4, 14,  6],
    [ 3, 11,  1,  9],
    [15,  7, 13,  5],
], dtype=np.float32) + 0.5) / 16.0 - 0.5

# Hand-crafted 9x11 chunky beveled pixel display glyphs for "MT-SUPER-POWER"
BIG_FONT = {
    "M": [
        "##.....##",
        "###...###",
        "####.####",
        "##.###.##",
        "##..#..##",
        "##.....##",
        "##.....##",
        "##.....##",
        "##.....##",
        "##.....##",
        "##.....##",
    ],
    "T": [
        "#########",
        "#########",
        "...###...",
        "...###...",
        "...###...",
        "...###...",
        "...###...",
        "...###...",
        "...###...",
        "...###...",
        "...###...",
    ],
    "-": [
        ".........",
        ".........",
        ".........",
        ".........",
        ".######..",
        ".######..",
        ".........",
        ".........",
        ".........",
        ".........",
        ".........",
    ],
    "S": [
        ".#######.",
        "#########",
        "##.....##",
        "##.......",
        ".#######.",
        "..#######",
        ".......##",
        ".......##",
        "##.....##",
        "#########",
        ".#######.",
    ],
    "U": [
        "##.....##",
        "##.....##",
        "##.....##",
        "##.....##",
        "##.....##",
        "##.....##",
        "##.....##",
        "##.....##",
        "##.....##",
        "#########",
        ".#######.",
    ],
    "P": [
        "########.",
        "#########",
        "##.....##",
        "##.....##",
        "##.....##",
        "#########",
        "########.",
        "##.......",
        "##.......",
        "##.......",
        "##.......",
    ],
    "E": [
        "#########",
        "#########",
        "##.......",
        "##.......",
        "#######..",
        "#######..",
        "##.......",
        "##.......",
        "##.......",
        "#########",
        "#########",
    ],
    "R": [
        "########.",
        "#########",
        "##.....##",
        "##.....##",
        "##.....##",
        "#########",
        "#######..",
        "##...##..",
        "##....##.",
        "##.....##",
        "##.....##",
    ],
    "O": [
        ".#######.",
        "#########",
        "##.....##",
        "##.....##",
        "##.....##",
        "##.....##",
        "##.....##",
        "##.....##",
        "##.....##",
        "#########",
        ".#######.",
    ],
    "W": [
        "##.....##",
        "##.....##",
        "##.....##",
        "##.....##",
        "##.....##",
        "##.....##",
        "##..#..##",
        "##.###.##",
        "####.####",
        "###...###",
        "##.....##",
    ],
}

# Crisp 4x5 (5x5 for M) pixel font for subtitle
SMALL_FONT = {
    "A": [".##.", "#..#", "####", "#..#", "#..#"],
    "C": [".###", "#...", "#...", "#...", ".###"],
    "D": ["###.", "#..#", "#..#", "#..#", "###."],
    "E": ["####", "#...", "###.", "#...", "####"],
    "F": ["####", "#...", "###.", "#...", "#..."],
    "G": [".###", "#...", "#.##", "#..#", ".###"],
    "I": ["###", ".#.", ".#.", ".#.", "###"],
    "K": ["#..#", "#.#.", "##..", "#.#.", "#..#"],
    "L": ["#...", "#...", "#...", "#...", "####"],
    "M": ["#...#", "##.##", "#.#.#", "#...#", "#...#"],
    "O": [".##.", "#..#", "#..#", "#..#", ".##."],
    "S": [".###", "#...", ".##.", "...#", "###."],
    "T": ["###", ".#.", ".#.", ".#.", ".#."],
    "U": ["#..#", "#..#", "#..#", "#..#", ".##."],
    "-": ["...", "...", "###", "...", "..."],
    "·": ["...", "...", ".#.", "...", "..."],
    " ": ["..", "..", "..", "..", ".."],
}

TITLE = "MT-SUPER-POWER"
SUBTITLE = "FULL-STACK  ·  AUDIO  ·  GAME MODS"

STARS = [
    (16, 10, 0.0), (28, 36, 1.3), (12, 27, 2.7), (35, 16, 4.1),
    (224, 12, 0.8), (212, 35, 2.1), (228, 28, 3.6), (205, 14, 5.2),
    (46, 39, 1.9), (194, 9, 4.6),
]


def render_text_mask(text: str, font: dict[str, list[str]], spacing: int = 2) -> np.ndarray:
    glyphs = [font[ch] for ch in text]
    h = len(glyphs[0])
    total_w = sum(len(g[0]) for g in glyphs) + spacing * (len(glyphs) - 1)
    mask = np.zeros((h, total_w), dtype=bool)
    x = 0
    for g in glyphs:
        gw = len(g[0])
        for row_idx, row in enumerate(g):
            for col_idx, ch in enumerate(row):
                if ch == "#":
                    mask[row_idx, x + col_idx] = True
        x += gw + spacing
    return mask


def dilate_mask(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    h, w = mask.shape
    out = np.zeros_like(mask)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if abs(dx) + abs(dy) > radius + 1:
                continue
            y0_src = max(0, -dy)
            y1_src = min(h, h - dy)
            x0_src = max(0, -dx)
            x1_src = min(w, w - dx)
            out[y0_src + dy:y1_src + dy, x0_src + dx:x1_src + dx] |= mask[y0_src:y1_src, x0_src:x1_src]
    return out


def main() -> None:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u = (xx - W * 0.5) / float(H)
    v = (yy - H * 0.5) / float(H)
    bayer_tile = np.tile(BAYER_4X4, (H // 4 + 1, W // 4 + 1))[:H, :W]

    title_mask = render_text_mask(TITLE, BIG_FONT, spacing=2)
    th, tw = title_mask.shape
    tx0 = (W - tw) // 2
    ty0 = 11

    canvas_title = np.zeros((H, W), dtype=bool)
    canvas_title[ty0:ty0 + th, tx0:tx0 + tw] = title_mask
    canvas_outline = dilate_mask(canvas_title, radius=1) & (~canvas_title)

    canvas_shadow1 = np.zeros((H, W), dtype=bool)
    canvas_shadow1[ty0 + 1:ty0 + th + 1, tx0 + 1:tx0 + tw + 1] = title_mask
    canvas_shadow2 = np.zeros((H, W), dtype=bool)
    canvas_shadow2[ty0 + 2:ty0 + th + 2, tx0 + 2:tx0 + tw + 2] = title_mask
    canvas_shadow = (canvas_shadow1 | canvas_shadow2) & (~canvas_title)

    sub_mask = render_text_mask(SUBTITLE, SMALL_FONT, spacing=1)
    sh, sw = sub_mask.shape
    sx0 = (W - sw) // 2
    sy0 = 32
    canvas_sub = np.zeros((H, W), dtype=bool)
    canvas_sub[sy0:sy0 + sh, sx0:sx0 + sw] = sub_mask
    canvas_sub_shadow = np.zeros((H, W), dtype=bool)
    canvas_sub_shadow[sy0 + 1:sy0 + sh + 1, sx0 + 1:sx0 + sw + 1] = sub_mask
    canvas_sub_shadow &= (~canvas_sub)

    corner_cut = np.zeros((H, W), dtype=bool)
    border_mask = np.zeros((H, W), dtype=bool)
    for cy in range(H):
        for cx in range(W):
            dx = min(cx, W - 1 - cx)
            dy = min(cy, H - 1 - cy)
            if dx + dy < 3:
                corner_cut[cy, cx] = True
            elif dx == 0 or dy == 0 or (dx + dy == 3):
                border_mask[cy, cx] = True

    frames: list[Image.Image] = []

    for f in range(N_FRAMES):
        phase = 2.0 * math.pi * f / N_FRAMES
        ct, st = math.cos(phase), math.sin(phase)

        wx = u + 0.34 * np.sin(v * 3.8 + phase) + 0.18 * np.cos(u * 1.9 - phase)
        wy = v + 0.28 * np.cos(u * 2.1 + phase) + 0.14 * np.sin(v * 4.5 - phase)

        f1 = np.sin(wx * 2.2 + wy * 2.6 + phase)
        f2 = np.cos(wx * 3.1 - wy * 2.0 - phase)
        f3 = np.sin((wx * 1.4 - wy * 3.2) + 0.6 * ct + 0.6 * st)
        ribbon_y = 0.08 + 0.16 * np.sin(u * 1.45 + phase) + 0.08 * np.cos(u * 2.6 - phase)
        ribbon = np.exp(-((v - ribbon_y) / 0.26) ** 2)
        contour = 0.5 + 0.5 * np.sin((wx * 3.4 + wy * 5.2) + phase)

        field = (
            0.28 * (0.5 + 0.5 * f1)
            + 0.22 * (0.5 + 0.5 * f2)
            + 0.16 * (0.5 + 0.5 * f3)
            + 0.42 * ribbon
            + 0.10 * contour
        )

        dist_x = (xx / W - 0.5) * 2.0
        dist_y = (yy / H - 0.5) * 2.0
        vignette = np.clip(1.0 - 0.52 * (dist_x ** 2) - 0.32 * (dist_y ** 2), 0.08, 1.0)
        val = np.clip(field * vignette * 0.92, 0.0, 0.999)

        n_stops = len(PALETTE) - 1
        scaled = val * n_stops + bayer_tile * 0.92
        idx = np.clip(np.floor(scaled + 0.5).astype(np.int32), 0, n_stops)
        rgb = PALETTE[idx].copy()

        # Subtle CRT scanline modulation
        rgb[1::2] = (rgb[1::2].astype(np.float32) * 0.91).astype(np.uint8)

        # Twinkling margin stars
        for sx, sy, sp in STARS:
            twinkle = 0.5 + 0.5 * math.sin(phase + sp)
            if twinkle > 0.72:
                rgb[sy, sx] = [245, 206, 126] if twinkle > 0.9 else [125, 178, 174]

        # Subtle pixel hairline divider
        div_y = 27
        for dx in range(tx0 + 8, tx0 + tw - 8):
            if (dx + f // 2) % 4 == 0:
                rgb[div_y, dx] = [56, 86, 98]

        # Typography compositing
        rgb[canvas_shadow] = [7, 10, 16]
        rgb[canvas_outline] = [10, 14, 22]

        sweep_pos = -40.0 + (W + 90.0) * (f / N_FRAMES)
        diag = xx + yy * 1.4 - sweep_pos
        sheen_core = np.abs(diag) < 5.5
        sheen_edge = (np.abs(diag) >= 5.5) & (np.abs(diag) < 10.5)

        local_y = yy - ty0
        rgb[canvas_title & (local_y <= 2)] = [246, 249, 252]
        rgb[canvas_title & (local_y > 2) & (local_y <= 7)] = [218, 229, 238]
        rgb[canvas_title & (local_y > 7)] = [166, 186, 202]

        rgb[canvas_title & sheen_edge] = [174, 228, 220]
        rgb[canvas_title & sheen_core] = [255, 224, 142]

        hyphen_x1 = tx0 + 2 * 11
        hyphen_x2 = tx0 + 8 * 11
        hyphen_zone = canvas_title & (
            ((xx >= hyphen_x1) & (xx < hyphen_x1 + 9))
            | ((xx >= hyphen_x2) & (xx < hyphen_x2 + 9))
        )
        rgb[hyphen_zone & (~sheen_core)] = [235, 178, 86]

        rgb[canvas_sub_shadow] = [8, 11, 18]
        rgb[canvas_sub] = [162, 184, 202]
        rgb[border_mask] = [42, 58, 76]

        rgba = np.zeros((H, W, 4), dtype=np.uint8)
        rgba[:, :, :3] = rgb
        rgba[:, :, 3] = 255
        rgba[corner_cut, 3] = 0
        frames.append(Image.fromarray(rgba, mode="RGBA"))

    # Build a shared 64-color global palette (index 0 reserved for transparency)
    sample_strip = Image.new("RGB", (W, H * 4))
    for i_s, f_idx in enumerate([0, 12, 24, 36]):
        sample_strip.paste(frames[f_idx].convert("RGB"), (0, i_s * H))
    pal_img = sample_strip.quantize(colors=63, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    raw_pal = pal_img.getpalette()[:63 * 3]
    final_pal = [0, 0, 0] + raw_pal + [0] * (256 * 3 - 64 * 3)
    pal_colors = np.array(raw_pal, dtype=np.int32).reshape(-1, 3)

    gif_frames: list[Image.Image] = []
    for small in frames:
        s_rgb = np.array(small.convert("RGB"), dtype=np.int32).reshape(-1, 3)
        s_alpha = np.array(small.getchannel("A")).reshape(-1)
        dists = np.sum((s_rgb[:, None, :] - pal_colors[None, :, :]) ** 2, axis=2)
        nearest = np.argmin(dists, axis=1) + 1
        nearest[s_alpha == 0] = 0
        p_small = Image.fromarray(nearest.reshape(H, W).astype(np.uint8), mode="P")
        p_small.putpalette(final_pal)
        gif_frames.append(p_small.resize((W * SCALE, H * SCALE), resample=Image.NEAREST))

    OUT_GIF.parent.mkdir(parents=True, exist_ok=True)
    gif_frames[0].save(
        OUT_GIF,
        save_all=True,
        append_images=gif_frames[1:],
        duration=int(round(1000 / FPS)),
        loop=0,
        transparency=0,
        disposal=2,
        optimize=True,
    )
    print(f"Generated {OUT_GIF} ({W*SCALE}x{H*SCALE}, {N_FRAMES} frames @ {FPS}fps, {OUT_GIF.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
