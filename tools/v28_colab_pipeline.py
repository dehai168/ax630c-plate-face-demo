#!/usr/bin/env python3
"""
v2.8 Step 2 Colab Pipeline (OCR GA36 Finetune + ColorV3 Dark-Blue Augmentation + Pulsar2 8.0 AX620E):
1. Clone chinese_license_plate_generator and generate balanced GA36 OCR plates (31 prov + repeat + double).
2. Fine-tune plate_rec_finetune.onnx (v2.7) -> plate_rec_v28.onnx using real crops + GA36 crops.
3. Re-train ColorV3-ReLU6 with dark-blue/shadow augmentation -> plate_color5_v28.onnx.
4. Quantize both OCR (U16) and ColorV3 (U16+S8) for NPU1 and NPU2 with Pulsar2 8.0 (AX620E, compiler.check=1).
5. Persist models & report to /content/drive/MyDrive/ax630c_v25_rc_persist/v28/.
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

PERSIST_DIR = "/content/drive/MyDrive/ax630c_v25_rc_persist"
V28_DRIVE = os.path.join(PERSIST_DIR, "v28")
WORK_DIR = "/content/v28_work"
REPO_DIR = "/content/ax630c-plate-face-demo"
GEN_DIR = "/content/chinese_license_plate_generator"
os.makedirs(V28_DRIVE, exist_ok=True)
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


def main():
    t0 = time.time()
    run("pip -q install onnx onnxruntime onnx2torch opencv-python-headless")
    if not os.path.exists(REPO_DIR):
        run(f"git clone -b v2.8-dev https://github.com/dehai168/ax630c-plate-face-demo.git {REPO_DIR}")
    else:
        run("git fetch --all --tags && git checkout -B v2.8-dev origin/v2.8-dev", cwd=REPO_DIR)

    if not os.path.exists(GEN_DIR):
        run(f"git clone --depth 1 https://github.com/Pengfei8324/chinese_license_plate_generator.git {GEN_DIR}")

    real_tar = find_file("v26_color5_pack.tar")
    cbl_cands = glob.glob("/content/drive/MyDrive/**/cblprd_v28_pack.tar", recursive=True)
    cbl_tar = cbl_cands[0] if cbl_cands else ""
    real_dir = os.path.join(WORK_DIR, "real")
    cbl_dir = os.path.join(WORK_DIR, "cblprd")
    synth_dir = os.path.join(WORK_DIR, "synth_ga36")
    os.makedirs(real_dir, exist_ok=True)
    if not os.path.exists(os.path.join(real_dir, "manifest.json")):
        run(f'tar -xf "{real_tar}" -C "{real_dir}"')
    if cbl_tar and not os.path.exists(os.path.join(cbl_dir, "manifest.json")):
        os.makedirs(cbl_dir, exist_ok=True)
        run(f'tar -xf "{cbl_tar}" -C "{cbl_dir}"')

    # 1. Generate GA36 synthetic dataset (if not already generated)
    if not os.path.exists(os.path.join(synth_dir, "synth_manifest.json")):
        run(
            f'python3 "{REPO_DIR}/tools/gen_synth_plates_v28.py" '
            f'--gen_dir "{GEN_DIR}" --out_dir "{synth_dir}" --per_prov 80 --n_repeat 1500 --n_double 600'
        )

    # 2. Fine-tune OCR from v2.7 plate_rec_finetune.onnx (or reuse if SKIP_REC=1)
    out_rec_onnx = os.path.join(WORK_DIR, "plate_rec_v28.onnx")
    if os.environ.get("SKIP_REC", "0") == "1" and os.path.exists(out_rec_onnx):
        print("Reusing existing", out_rec_onnx, flush=True)
    else:
        ex_arg = f'--extra_real_dir "{cbl_dir}" ' if cbl_tar else ""
        run(
            f'python3 "{REPO_DIR}/tools/train_rec_v27.py" '
            f'--base_onnx "{REPO_DIR}/models/onnx/plate_rec_finetune.onnx" '
            f'--real_dir "{real_dir}" {ex_arg}--synth_dir "{synth_dir}" '
            f'--out_onnx "{out_rec_onnx}" --epochs 10 --batch_size 128 --lr 4e-5'
        )
    shutil.copy2(out_rec_onnx, os.path.join(V28_DRIVE, "plate_rec_v28.onnx"))

    # 3. Retrain ColorV3-ReLU6 with dark-blue augmentation (+ CBLPRD extra pack)
    out_col_dir = os.path.join(WORK_DIR, "color_v28")
    os.makedirs(out_col_dir, exist_ok=True)
    ex_col = f'--extra-pack "{cbl_tar}" ' if cbl_tar else ""
    run(
        f'python3 "{REPO_DIR}/tools/train_color_v3_relu6.py" '
        f'--pack "{real_tar}" {ex_col}--out-dir "{out_col_dir}"'
    )
    out_col_onnx = os.path.join(out_col_dir, "plate_color_v3_relu6.onnx")
    shutil.copy2(out_col_onnx, os.path.join(V28_DRIVE, "plate_color5_v28.onnx"))

    # 4. Prepare calibration tars & unpack Pulsar2 8.0 Lite
    rec_calib = os.path.join(WORK_DIR, "rec_calib64.tar")
    with tarfile.open(rec_calib, "w") as tf:
        for p in sorted(glob.glob(os.path.join(synth_dir, "imgs", "*.jpg")))[:64]:
            tf.add(p, arcname=os.path.basename(p))
    col_calib = os.path.join(real_dir, "calib_v26_color5.tar")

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

    # 5. Quantize OCR (U16) and ColorV3 (U16+S8) for NPU1 & NPU2
    report = {"rec_onnx_sha256": sha256(out_rec_onnx), "col_onnx_sha256": sha256(out_col_onnx)}
    for npu in ("NPU1", "NPU2"):
        # OCR U16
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
        run(f'"{p2_bin}" build --input "{out_rec_onnx}" --config "{p_cfg}" --output_dir "{od}" --output_name "plate_rec_v28_{npu.lower()}.axmodel"')
        ax_p = os.path.join(od, f"plate_rec_v28_{npu.lower()}.axmodel")
        shutil.copy2(ax_p, os.path.join(V28_DRIVE, os.path.basename(ax_p)))
        report[f"rec_{npu.lower()}_sha256"] = sha256(ax_p)

        # ColorV3 U16+S8
        cfg_col = {
            "model_type": "ONNX", "target_hardware": "AX620E", "npu_mode": npu,
            "quant": {
                "input_configs": [{"tensor_name": "data", "calibration_dataset": col_calib, "calibration_format": "Image",
                                   "calibration_size": -1, "calibration_mean": [0.0, 0.0, 0.0], "calibration_std": [255.0, 255.0, 255.0]}],
                "calibration_method": "MinMax", "precision_analysis": True, "precision_analysis_method": "EndToEnd",
                "layer_configs": [{"start_tensor_names": ["DEFAULT"], "end_tensor_names": ["DEFAULT"], "data_type": "U16", "weight_data_type": "S8"}],
            },
            "input_processors": [{"tensor_name": "data", "tensor_format": "BGR", "src_format": "BGR", "src_dtype": "U8", "src_layout": "NHWC"}],
            "compiler": {"check": 1},
        }
        c_cfg = os.path.join(WORK_DIR, f"col_{npu.lower()}.json")
        json.dump(cfg_col, open(c_cfg, "w"), indent=2)
        cod = os.path.join(WORK_DIR, f"out_col_{npu.lower()}")
        run(f'"{p2_bin}" build --input "{out_col_onnx}" --config "{c_cfg}" --output_dir "{cod}" --output_name "plate_color5_v28_{npu.lower()}.axmodel"')
        cax_p = os.path.join(cod, f"plate_color5_v28_{npu.lower()}.axmodel")
        shutil.copy2(cax_p, os.path.join(V28_DRIVE, os.path.basename(cax_p)))
        report[f"col_{npu.lower()}_sha256"] = sha256(cax_p)

    report["elapsed_sec"] = round(time.time() - t0, 1)
    json.dump(report, open(os.path.join(V28_DRIVE, "v28_report.json"), "w"), indent=2)
    print("V28 COLAB PIPELINE DONE!", json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
