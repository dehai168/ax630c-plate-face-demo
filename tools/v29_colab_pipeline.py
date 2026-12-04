#!/usr/bin/env python3
"""
v2.9 Colab Pipeline (Detector y5fu 4-kp Fine-Tune + OCR Fine-Tune + Pulsar2 8.0 AX620E):
1. Unpack v29_det_pack.tar (462 full-scene images, 515 4-kp plates) and fine-tune plate_det_y5fu_384x640.onnx -> plate_det_v29.onnx.
2. Unpack v26_color5_pack.tar + cblprd_v28_pack.tar + v29_rec_extra_pack.tar + GA36 synth,
   oversample police ('警') & v2.9 new plates, fine-tune plate_rec_finetune.onnx (v2.8) -> plate_rec_v29.onnx.
3. Quantize plate_det_v29 (INT8 default, RGB) and plate_rec_v29 (U16, BGR) for NPU1 and NPU2 with Pulsar2 8.0.
4. Persist models & report to /content/drive/MyDrive/ax630c_v25_rc_persist/v29/.
"""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

import cv2
import numpy as np

PERSIST_DIR = "/content/drive/MyDrive/ax630c_v25_rc_persist"
V29_DRIVE = os.path.join(PERSIST_DIR, "v29")
WORK_DIR = "/content/v29_work"
REPO_DIR = "/content/ax630c-plate-face-demo"
GEN_DIR = "/content/chinese_license_plate_generator"
os.makedirs(V29_DRIVE, exist_ok=True)
os.makedirs(WORK_DIR, exist_ok=True)


def run(cmd, cwd=None, check=True):
    print(f"+ {cmd}", flush=True)
    p = subprocess.run(cmd, shell=True, cwd=cwd, text=True, capture_output=True)
    if p.stdout:
        print(p.stdout[-4000:], flush=True)
    if p.stderr:
        print(p.stderr[-2000:], file=sys.stderr, flush=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"Command failed (rc={p.returncode}): {cmd}")
    return p


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def find_file(name):
    cands = glob.glob(f"/content/drive/MyDrive/**/{name}", recursive=True)
    if not cands:
        raise FileNotFoundError(f"Missing {name} on Drive")
    return cands[0]


def make_det_calib_tar(det_dir, out_tar, max_n=64):
    with open(os.path.join(det_dir, "manifest.json"), "r", encoding="utf-8") as f:
        items = json.load(f)
    calib_imgs = os.path.join(WORK_DIR, "det_calib_imgs")
    os.makedirs(calib_imgs, exist_ok=True)
    # Stratified sample across p11 and p7
    p11 = [x for x in items if x.get("source") == "p11"][: max_n // 2]
    p7 = [x for x in items if x.get("source") != "p11"][: max_n - len(p11)]
    sel = p11 + p7
    with tarfile.open(out_tar, "w") as tf:
        for i, it in enumerate(sel):
            bgr = cv2.imread(os.path.join(det_dir, it["image"]))
            if bgr is None:
                continue
            ih, iw = bgr.shape[:2]
            r = min(640.0 / iw, 384.0 / ih)
            nw, nh = round(iw * r), round(ih * r)
            px, py = (640 - nw) // 2, (384 - nh) // 2
            canvas = np.zeros((384, 640, 3), dtype=np.uint8)
            canvas[py : py + nh, px : px + nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
            out_p = os.path.join(calib_imgs, f"det_{i:03d}.jpg")
            cv2.imwrite(out_p, canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            tf.add(out_p, arcname=f"det_{i:03d}.jpg")
    print(f"Created {out_tar} with {len(sel)} letterboxed 640x384 images", flush=True)


def build_merged_extra_rec(cbl_dir, v29_rec_dir, v26_dir, out_dir):
    os.makedirs(os.path.join(out_dir, "imgs"), exist_ok=True)
    merged = []

    def add_pack(src_dir, prefix, repeat_fn=None):
        mpath = os.path.join(src_dir, "manifest.json")
        if not os.path.exists(mpath):
            return
        with open(mpath, "r", encoding="utf-8") as f:
            raw = json.load(f)
        items = raw.get("samples", raw) if isinstance(raw, dict) else raw
        for idx, it in enumerate(items):
            rel = it.get("path") or it.get("image") or ""
            if not rel:
                continue
            src_img = os.path.join(src_dir, rel)
            if not os.path.exists(src_img):
                continue
            dst_rel = f"imgs/{prefix}_{idx}.jpg"
            dst_img = os.path.join(out_dir, dst_rel)
            if not os.path.exists(dst_img):
                shutil.copy2(src_img, dst_img)
            rep = repeat_fn(it) if repeat_fn else 1
            if rep <= 0:
                continue
            rec = dict(it)
            rec["path"] = dst_rel
            rec.pop("image", None)
            rec.setdefault("split", "train")
            for _ in range(rep):
                merged.append(rec)

    add_pack(cbl_dir, "cbl", lambda it: 1)
    add_pack(v29_rec_dir, "v29", lambda it: 2)
    # Also add police plates from v26_dir with 2x weight to fix trailing '警' without biasing provinces
    add_pack(v26_dir, "v26pol", lambda it: 2 if "警" in (it.get("text") or "") else 0)

    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"samples": merged}, f, ensure_ascii=False)
    print(f"Merged extra_real_dir: {len(merged)} samples", flush=True)


def main():
    t0 = time.time()
    run("pip -q install onnx onnxruntime onnx2torch onnxscript opencv-python-headless")
    if not os.path.exists(REPO_DIR):
        run(f"git clone -b v2.9-dev https://github.com/dehai168/ax630c-plate-face-demo.git {REPO_DIR}")
    else:
        run("git fetch --all --tags && git checkout -B v2.9-dev origin/v2.9-dev", cwd=REPO_DIR)

    if not os.path.exists(GEN_DIR):
        run(f"git clone --depth 1 https://github.com/Pengfei8324/chinese_license_plate_generator.git {GEN_DIR}")

    det_tar = find_file("v29_det_pack.tar")
    ccpd_cands = glob.glob("/content/drive/MyDrive/**/ccpd_v29_det_pack.tar", recursive=True)
    ccpd_tar = ccpd_cands[0] if ccpd_cands else ""
    v29_rec_tar = find_file("v29_rec_extra_pack.tar")
    real_tar = find_file("v26_color5_pack.tar")
    cbl_tar = find_file("cblprd_v28_pack.tar")

    det_dir = os.path.join(WORK_DIR, "det_pack")
    ccpd_dir = os.path.join(WORK_DIR, "ccpd_det")
    real_dir = os.path.join(WORK_DIR, "real")
    cbl_dir = os.path.join(WORK_DIR, "cblprd")
    v29_rec_dir = os.path.join(WORK_DIR, "v29_rec")
    merged_extra_dir = os.path.join(WORK_DIR, "merged_extra")
    synth_dir = os.path.join(WORK_DIR, "synth_ga36")

    packs = [(det_dir, det_tar), (real_dir, real_tar), (cbl_dir, cbl_tar), (v29_rec_dir, v29_rec_tar)]
    if ccpd_tar:
        packs.append((ccpd_dir, ccpd_tar))
    for d, t in packs:
        os.makedirs(d, exist_ok=True)
        if not os.path.exists(os.path.join(d, "manifest.json")):
            run(f'tar -xf "{t}" -C "{d}"')

    # 1. Fine-tune plate_det_y5fu_384x640 -> plate_det_v29.onnx (with CCPD replay!)
    out_det_onnx = os.path.join(WORK_DIR, "plate_det_v29.onnx")
    if os.environ.get("SKIP_DET", "0") == "1" and os.path.exists(out_det_onnx):
        print("Reusing existing", out_det_onnx, flush=True)
    else:
        ccpd_arg = f'--ccpd_dir "{ccpd_dir}" ' if ccpd_tar else ""
        run(
            f'python3 "{REPO_DIR}/tools/train_det_v29.py" '
            f'--base_onnx "{REPO_DIR}/models/onnx/plate_det_y5fu_384x640.onnx" '
            f'--det_dir "{det_dir}" {ccpd_arg}--out_onnx "{out_det_onnx}" '
            f'--epochs 12 --batch_size 16 --lr 3e-5'
        )
    shutil.copy2(out_det_onnx, os.path.join(V29_DRIVE, "plate_det_v29.onnx"))

    # 2. Reuse plate_rec_v29.onnx from Drive if already trained, else train
    out_rec_onnx = os.path.join(WORK_DIR, "plate_rec_v29.onnx")
    drive_rec_onnx = os.path.join(V29_DRIVE, "plate_rec_v29.onnx")
    if os.environ.get("FORCE_REC", "0") != "1" and os.path.exists(drive_rec_onnx):
        shutil.copy2(drive_rec_onnx, out_rec_onnx)
        print("Reused plate_rec_v29.onnx from Drive:", drive_rec_onnx, flush=True)
    else:
        if not os.path.exists(os.path.join(synth_dir, "synth_manifest.json")):
            run(
                f'python3 "{REPO_DIR}/tools/gen_synth_plates_v28.py" '
                f'--gen_dir "{GEN_DIR}" --out_dir "{synth_dir}" --per_prov 80 --n_repeat 1500 --n_double 600'
            )
        build_merged_extra_rec(cbl_dir, v29_rec_dir, real_dir, merged_extra_dir)
        run(
            f'python3 "{REPO_DIR}/tools/train_rec_v27.py" '
            f'--base_onnx "{REPO_DIR}/models/onnx/plate_rec_finetune.onnx" '
            f'--real_dir "{real_dir}" --extra_real_dir "{merged_extra_dir}" --synth_dir "{synth_dir}" '
            f'--out_onnx "{out_rec_onnx}" --epochs 8 --batch_size 128 --lr 2e-5'
        )
        shutil.copy2(out_rec_onnx, drive_rec_onnx)

    # 3. Calibration tars & Pulsar2 8.0 Lite
    det_calib = os.path.join(WORK_DIR, "det_calib64.tar")
    make_det_calib_tar(det_dir, det_calib, 64)

    need_rec_quant = any(not os.path.exists(os.path.join(V29_DRIVE, f"plate_rec_v29_{n}.axmodel")) for n in ("npu1", "npu2")) or os.environ.get("FORCE_REC", "0") == "1"
    rec_calib = os.path.join(WORK_DIR, "rec_calib64.tar")
    if need_rec_quant:
        if not os.path.exists(os.path.join(synth_dir, "imgs")):
            run(f'python3 "{REPO_DIR}/tools/gen_synth_plates_v28.py" --gen_dir "{GEN_DIR}" --out_dir "{synth_dir}" --per_prov 5 --n_repeat 10 --n_double 10')
        with tarfile.open(rec_calib, "w") as tf:
            for p in sorted(glob.glob(os.path.join(synth_dir, "imgs", "*.jpg")))[:64]:
                tf.add(p, arcname=os.path.basename(p))

    p2_dir = os.path.join(WORK_DIR, "pulsar2")
    if not os.path.exists(p2_dir):
        os.makedirs(p2_dir, exist_ok=True)
        lite_tar = os.path.join(WORK_DIR, "pulsar2_lite.tar.gz")
        parts = sorted(glob.glob("/content/drive/MyDrive/**/ax_pulsar2_8.0_lite_package.tar.gz.part*", recursive=True))
        if parts:
            with open(lite_tar, "wb") as out_f:
                for pt in parts:
                    with open(pt, "rb") as in_f:
                        shutil.copyfileobj(in_f, out_f, 1 << 20)
        else:
            lite_tar = find_file("ax_pulsar2_8.0_lite_package.tar.gz")
        run(f'tar -xzf "{lite_tar}" -C "{p2_dir}"')
    p2_bin = glob.glob(os.path.join(p2_dir, "**", "bin", "pulsar2"), recursive=True)[0]
    txt = open(p2_bin, encoding="utf-8", errors="ignore").read()
    if "/axnn/axnn/yamain/main.py" in txt:
        open(p2_bin, "w", encoding="utf-8").write(txt.replace("/axnn/axnn/yamain/main.py", "/axnn/yamain/main.py"))

    # 4. Quantize plate_det_v29 & plate_rec_v29 for NPU1 & NPU2
    report = {"det_onnx_sha256": sha256(out_det_onnx), "rec_onnx_sha256": sha256(out_rec_onnx)}
    for npu in ("NPU1", "NPU2"):
        # DET (RGB, U16 matching scripts/pulsar2_configs/plate_det_npu1_u16.json for sub-pixel keypoints)
        cfg_det = {
            "model_type": "ONNX", "target_hardware": "AX620E", "npu_mode": npu,
            "quant": {
                "input_configs": [{"tensor_name": "images", "calibration_dataset": det_calib, "calibration_format": "Image",
                                   "calibration_size": -1, "calibration_mean": [0, 0, 0], "calibration_std": [255.0, 255.0, 255.0]}],
                "calibration_method": "MinMax", "precision_analysis": True, "precision_analysis_method": "EndToEnd",
                "layer_configs": [{"start_tensor_names": ["DEFAULT"], "end_tensor_names": ["DEFAULT"], "data_type": "U16"}],
            },
            "input_processors": [{"tensor_name": "images", "tensor_format": "RGB", "src_format": "RGB", "src_dtype": "U8", "src_layout": "NHWC"}],
            "compiler": {"check": 0},
        }
        d_cfg = os.path.join(WORK_DIR, f"det_{npu.lower()}.json")
        json.dump(cfg_det, open(d_cfg, "w"), indent=2)
        dod = os.path.join(WORK_DIR, f"out_det_{npu.lower()}")
        run(f'"{p2_bin}" build --input "{out_det_onnx}" --config "{d_cfg}" --output_dir "{dod}" --output_name "plate_det_v29_{npu.lower()}.axmodel"')
        dax_p = os.path.join(dod, f"plate_det_v29_{npu.lower()}.axmodel")
        shutil.copy2(dax_p, os.path.join(V29_DRIVE, os.path.basename(dax_p)))
        report[f"det_{npu.lower()}_sha256"] = sha256(dax_p)

        # REC (U16, BGR) - reuse from Drive if already quantized
        drive_rec_ax = os.path.join(V29_DRIVE, f"plate_rec_v29_{npu.lower()}.axmodel")
        if not need_rec_quant and os.path.exists(drive_rec_ax):
            report[f"rec_{npu.lower()}_sha256"] = sha256(drive_rec_ax)
        else:
            cfg_rec = {
                "model_type": "ONNX", "target_hardware": "AX620E", "npu_mode": npu,
                "quant": {
                    "input_configs": [{"tensor_name": "data", "calibration_dataset": rec_calib, "calibration_format": "Image",
                                       "calibration_size": -1, "calibration_mean": [127.5, 127.5, 127.5], "calibration_std": [127.5, 127.5, 127.5]}],
                    "calibration_method": "MinMax", "precision_analysis": True, "precision_analysis_method": "EndToEnd",
                    "layer_configs": [{"start_tensor_names": ["DEFAULT"], "end_tensor_names": ["DEFAULT"], "data_type": "U16"}],
                },
                "input_processors": [{"tensor_name": "data", "tensor_format": "BGR", "src_format": "BGR", "src_dtype": "U8", "src_layout": "NHWC"}],
                "compiler": {"check": 1},
            }
            p_cfg = os.path.join(WORK_DIR, f"rec_{npu.lower()}.json")
            json.dump(cfg_rec, open(p_cfg, "w"), indent=2)
            od = os.path.join(WORK_DIR, f"out_rec_{npu.lower()}")
            run(f'"{p2_bin}" build --input "{out_rec_onnx}" --config "{p_cfg}" --output_dir "{od}" --output_name "plate_rec_v29_{npu.lower()}.axmodel"')
            ax_p = os.path.join(od, f"plate_rec_v29_{npu.lower()}.axmodel")
            shutil.copy2(ax_p, drive_rec_ax)
            report[f"rec_{npu.lower()}_sha256"] = sha256(ax_p)

    report["elapsed_sec"] = round(time.time() - t0, 1)
    rep_p = os.path.join(V29_DRIVE, "v29_report.json")
    json.dump(report, open(rep_p, "w"), indent=2)
    print("DONE v2.9:", json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
