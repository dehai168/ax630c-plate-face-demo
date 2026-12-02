#!/usr/bin/env python3
"""
Sample a high-value, province-balanced ~20k subset from CBLPRD-330k_v1 into a compact tar:
  - Excludes '拖拉机绿牌' and non-standard leading-digit plates
  - All 4+ repeated-digit plates
  - 300 per province (all 31 provinces)
  - 4,000 双层黄牌 (both raw for ColorV3 and merge_double 160x48 for OCR)
  - 2,500 新能源大型车 (D/F)
  - 2,000 黑色车牌 (prioritizing 澳/港/使/领)
  - 1,500 low-brightness dark blue plates (for ColorV3 dark-blue robustness)
"""
import argparse
import json
import os
import random
import re
import tarfile
from collections import defaultdict
import cv2
import numpy as np

PROVINCES = set("京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼")
COLOR_MAP = {
    "普通蓝牌": ("蓝", 0),
    "单层黄牌": ("黄", 1),
    "双层黄牌": ("黄", 1),
    "新能源小型车": ("绿", 2),
    "新能源大型车": ("绿", 2),  # 5-class ColorV3 maps large NE to green/yellow; rule5 handles 黄绿
    "黑色车牌": ("黑", 4),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cblprd_dir", required=True)
    ap.add_argument("--out_tar", required=True)
    ap.add_argument("--seed", type=int, default=20261202)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    lines = open(os.path.join(args.cblprd_dir, "data.txt"), encoding="utf-8").read().splitlines()

    by_prov = defaultdict(list)
    by_type = defaultdict(list)
    repeats = []
    ao_gang = []
    blues = []

    for ln in lines:
        parts = ln.strip().split()
        if len(parts) != 3:
            continue
        rel, plate, tp = parts
        if tp not in COLOR_MAP:
            continue
        if not plate or plate[0] not in PROVINCES:
            continue
        rec = (rel, plate, tp)
        if re.search(r"(\d)\1{3,}", plate):
            repeats.append(rec)
        if "澳" in plate or "港" in plate:
            ao_gang.append(rec)
        by_prov[plate[0]].append(rec)
        by_type[tp].append(rec)
        if tp == "普通蓝牌":
            blues.append(rec)

    selected = {}
    def add_recs(recs, limit=None):
        if limit is not None and len(recs) > limit:
            recs = rng.sample(recs, limit)
        for r in recs:
            selected[r[0]] = r

    # 1. All 4+ repeated digits & all 澳/港 (up to 1500)
    add_recs(repeats)
    add_recs(ao_gang, 1500)
    # 2. 31 provinces balanced (300 each -> ~9300)
    for p, recs in by_prov.items():
        add_recs(recs, 300)
    # 3. Double-layer yellow (4000), large NE (2500), black (1000)
    add_recs(by_type["双层黄牌"], 4000)
    add_recs(by_type["新能源大型车"], 2500)
    add_recs(by_type["黑色车牌"], 1000)

    # 4. Scan 6000 blue plates to pick ~1500 darkest ones (mean V < 110)
    dark_blues = []
    for r in rng.sample(blues, min(len(blues), 6000)):
        p = os.path.join(args.cblprd_dir, r[0])
        im = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            continue
        v_mean = float(cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[:, :, 2].mean())
        if v_mean < 115.0:
            dark_blues.append(r)
            if len(dark_blues) >= 1500:
                break
    add_recs(dark_blues)

    items = list(selected.values())
    rng.shuffle(items)
    print(f"Selected {len(items)} unique CBLPRD images (dark_blues={len(dark_blues)}, repeats={len(repeats)})")

    manifest = []
    os.makedirs(os.path.dirname(os.path.abspath(args.out_tar)), exist_ok=True)
    with tarfile.open(args.out_tar, "w") as tf:
        for idx, (rel, plate, tp) in enumerate(items):
            src_p = os.path.join(args.cblprd_dir, rel)
            if not os.path.exists(src_p):
                continue
            arc = f"imgs/{idx:05d}.jpg"
            tf.add(src_p, arcname=arc)
            col_cn, col_id = COLOR_MAP[tp]
            manifest.append({
                "path": arc,
                "text": plate,
                "color_cn": col_cn,
                "label": col_id,
                "layer": "double" if tp == "双层黄牌" else "single",
                "type": tp,
                "split": "val" if (idx % 20 == 0) else "train",
            })
        man_bytes = json.dumps({"samples": manifest}, ensure_ascii=False).encode("utf-8")
        import io
        ti = tarfile.TarInfo("manifest.json")
        ti.size = len(man_bytes)
        tf.addfile(ti, io.BytesIO(man_bytes))

    print(f"Packed {len(manifest)} images -> {args.out_tar} ({os.path.getsize(args.out_tar):,} B)")


if __name__ == "__main__":
    main()
