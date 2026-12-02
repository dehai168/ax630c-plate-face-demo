#!/usr/bin/env python3
"""
v2.8 Authentic GA36 Chinese License Plate Generator (powered by chinese_license_plate_generator).
Generates 160x48 OCR training crops matching plate_rec.cpp preprocessing (merge_double + right-pad 128),
specifically targeting v2.8 Step 2 weaknesses:
  1. All 31 provinces balanced (extra focus on 宁/晋/藏/辽/桂/琼/青/陕/新/吉/蒙)
  2. Repeated consecutive digits/letters (11111, 8888, 08888, 0000, 0920, etc.)
  3. Double-layer yellow & trailer plates (yellow_220.PNG -> exact C++ merge_double)
  4. Large new-energy D/F plates & confusing tail chars (0 vs Q vs D)
"""
import argparse
import json
import os
import random
import sys
import cv2
import numpy as np

PROVINCES = list("京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼")
WEAK_PROVS = list("宁晋藏辽桂琼青陕新吉蒙赣甘")
LETTERS = list("ABCDEFGHJKLMNPQRSTUVWXYZ")
DIGITS = list("0123456789")
ALNUM = LETTERS + DIGITS


def render_ga36(gen, plate_number, bg_color, is_double, rng):
    height = 220 if is_double else 140
    number_xy = gen.get_location_multi(plate_number, height)
    bg_path = os.path.join(gen.adr_plate_model, f"{bg_color}_{height}.PNG")
    img = cv2.imread(bg_path)
    if img is None:
        raise FileNotFoundError(bg_path)
    img = cv2.resize(img, (440 if len(plate_number) == 7 else 480, height))

    enhance = rng.random() < 0.6
    for i, ch in enumerate(plate_number):
        if len(plate_number) == 8:
            font_img = gen.font_imgs.get(f"green_{ch}")
            if font_img is None:
                font_img = gen.font_imgs.get(f"140_{ch}")
        else:
            font_img = gen.font_imgs.get(f"{height}_{ch}")
            if font_img is None:
                font_img = gen.font_imgs.get(f"220_{'up' if i < 2 else 'down'}_{ch}")
        if font_img is None:
            return None

        if enhance:
            k = rng.choice([2, 3])
            kernel = np.ones((k, k), np.uint8)
            if rng.random() < 0.5:
                font_img = cv2.erode(font_img, kernel, iterations=1)
            else:
                font_img = cv2.dilate(font_img, kernel, iterations=1)

        is_red = ch in ("警", "使", "领")
        x1, y1, x2, y2 = number_xy[i]
        fg = cv2.resize(font_img, (x2 - x1, y2 - y1))
        crop = img[y1:y2, x1:x2, :]
        if is_red:
            crop[fg < 200, :] = [0, 0, 255]
        elif "blue" in bg_color or "black" in bg_color:
            crop[fg < 200, :] = [255, 255, 255]
        else:
            crop[fg < 200, :] = [0, 0, 0]

    # Perspective & environmental degradation
    h, w = img.shape[:2]
    pts1 = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dx, dy = w * 0.045, h * 0.075
    pts2 = np.float32([
        [rng.uniform(-dx, dx), rng.uniform(-dy, dy)],
        [w + rng.uniform(-dx, dx), rng.uniform(-dy, dy)],
        [w + rng.uniform(-dx, dx), h + rng.uniform(-dy, dy)],
        [rng.uniform(-dx, dx), h + rng.uniform(-dy, dy)],
    ])
    M = cv2.getPerspectiveTransform(pts1, pts2)
    img = cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

    # Lighting gradient + brightness/contrast (including dark blue / overcast)
    alpha = rng.uniform(0.45 if "blue" in bg_color else 0.65, 1.30)
    beta = rng.uniform(-30, 25)
    img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if rng.random() < 0.35:
        grad = np.linspace(rng.uniform(0.6, 1.0), rng.uniform(0.6, 1.0), w, dtype=np.float32)[None, :, None]
        img = np.clip(img.astype(np.float32) * grad, 0, 255).astype(np.uint8)
    if rng.random() < 0.45:
        k = rng.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), rng.uniform(0.3, 1.2))
    if rng.random() < 0.35:
        noise = np.random.normal(0, rng.uniform(2, 7), img.shape).astype(np.float32)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # Exact plate_rec.cpp preprocessing
    if is_double:
        up = img[0 : max(1, h * 5 // 12), :]
        down = img[h // 3 :, :]
        up = cv2.resize(up, (down.shape[1], down.shape[0]))
        img = cv2.hconcat([up, down])
        h, w = img.shape[:2]

    TH, TW = 48, 160
    rw = min(TW, max(1, int(np.ceil(TH * (w / max(1, h))))))
    canvas = np.full((TH, TW, 3), 128, dtype=np.uint8)
    canvas[:, :rw] = cv2.resize(img, (rw, TH))
    q = rng.randint(40, 95)
    _, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def sample_spec(category, prov, rng):
    if category == "repeat":
        ch = rng.choice(DIGITS)
        mode = rng.choice(["5same", "4same_ne", "4same_blue", "3same_pol", "0000_dbl"])
        if mode == "5same":
            return f"{prov}{rng.choice(LETTERS)}{ch * 5}", rng.choice(["blue", "yellow"]), False
        if mode == "4same_ne":
            d0 = rng.choice(DIGITS)
            s = f"{d0}{ch * 4}" if rng.random() < 0.6 else f"{ch * 4}{d0}"
            return f"{prov}{rng.choice(LETTERS)}{s}{rng.choice(['D', 'F'])}", "green_truck", False
        if mode == "4same_blue":
            pos = rng.randint(0, 1)
            s = f"{rng.choice(ALNUM)}{ch * 4}" if pos == 0 else f"{ch * 4}{rng.choice(ALNUM)}"
            return f"{prov}{rng.choice(LETTERS)}{s}", "blue", False
        if mode == "3same_pol":
            d0 = rng.choice(DIGITS)
            s = f"0{ch * 3}" if rng.random() < 0.4 else f"{d0}{ch * 2}{d0}"
            return f"{prov}{rng.choice(LETTERS)}{s}警", "white", False
        return f"{prov}{rng.choice(LETTERS + ['O'])}{ch * 5}", "yellow", True

    if category == "double":
        if rng.random() < 0.55:
            body = "".join(rng.choice(ALNUM if i < 2 else DIGITS) for i in range(4))
            return f"{prov}{rng.choice(LETTERS)}{body}挂", "yellow", True
        body = "".join(rng.choice(ALNUM if i < 2 else DIGITS) for i in range(5))
        return f"{prov}{rng.choice(LETTERS)}{body}", "yellow", True

    # Balanced province mix
    r = rng.random()
    if prov == "粤" and r < 0.08:
        return f"粤Z{''.join(rng.choice(ALNUM) for _ in range(4))}{rng.choice(['港', '澳'])}", "black", False
    if r < 0.12:
        d5 = "".join(rng.choice(DIGITS) for _ in range(5))
        return f"{prov}{rng.choice(LETTERS)}{d5}{rng.choice(['D', 'F'])}", "green_truck", False
    if r < 0.24:
        return f"{prov}{rng.choice(LETTERS)}{rng.choice(['D', 'F'])}{rng.choice(ALNUM)}{''.join(rng.choice(DIGITS) for _ in range(4))}", "green_car", False
    if r < 0.34:
        c2 = "0" if rng.random() < 0.15 else rng.choice(LETTERS)
        return f"{prov}{c2}{''.join(rng.choice(DIGITS) for _ in range(4))}警", "white", False
    if r < 0.42:
        return f"{prov}{rng.choice(LETTERS)}{''.join(rng.choice(ALNUM if i < 1 else DIGITS) for i in range(4))}学", "yellow", False
    col = "yellow" if rng.random() < 0.30 else "blue"
    n_let = rng.randint(0, 2)
    chars = [rng.choice(DIGITS) for _ in range(5)]
    for pos in rng.sample(range(5), n_let):
        chars[pos] = rng.choice(LETTERS)
    return f"{prov}{rng.choice(LETTERS)}{''.join(chars)}", col, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_dir", required=True, help="Path to chinese_license_plate_generator")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--per_prov", type=int, default=120)
    ap.add_argument("--n_repeat", type=int, default=1500)
    ap.add_argument("--n_double", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=20261202)
    args = ap.parse_args()

    sys.path.insert(0, os.path.abspath(args.gen_dir))
    from generate_multi_plate import MultiPlateGenerator

    gen = MultiPlateGenerator(
        os.path.join(args.gen_dir, "plate_model"),
        os.path.join(args.gen_dir, "font_model"),
    )
    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    os.makedirs(os.path.join(args.out_dir, "imgs"), exist_ok=True)

    tasks = []
    for prov in PROVINCES:
        n = args.per_prov + (80 if prov in WEAK_PROVS else 0)
        for _ in range(n):
            tasks.append(("prov", prov))
    for _ in range(args.n_repeat):
        tasks.append(("repeat", rng.choice(PROVINCES)))
    for _ in range(args.n_double):
        tasks.append(("double", rng.choice(WEAK_PROVS + ["鲁", "豫", "皖", "鄂", "川", "苏"])))

    manifest = []
    idx = 0
    for cat, prov in tasks:
        text, bg_col, is_dbl = sample_spec(cat, prov, rng)
        im = render_ga36(gen, text, bg_col, is_dbl, rng)
        if im is None:
            continue
        rel = f"imgs/ga36_{idx:05d}.jpg"
        cv2.imwrite(os.path.join(args.out_dir, rel), im)
        manifest.append({"path": rel, "text": text, "color": bg_col, "layer": "double" if is_dbl else "single", "src": f"ga36_{cat}"})
        idx += 1

    with open(os.path.join(args.out_dir, "synth_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False)
    print(f"Generated {len(manifest)} GA36 plates (prov+repeat+double) -> {args.out_dir}")


if __name__ == "__main__":
    main()
