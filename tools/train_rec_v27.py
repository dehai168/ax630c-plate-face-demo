#!/usr/bin/env python3
"""
v2.7 Province-Balanced OCR Fine-Tuning Script (Colab / GPU).
Loads models/onnx/plate_rec_finetune.onnx via onnx2torch, fine-tunes with CTCLoss
using real Label Studio crops (with 京 capped) + balanced synthetic 31-province crops,
and exports models/onnx/plate_rec_v27.onnx (fixed 1x3x48x160 for Pulsar2 8.0 U16).
"""
import argparse
import json
import os
import random
from collections import Counter

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnx2torch import convert
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

TOKENS = [
    "", "'", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
    "云", "京", "冀", "吉", "学", "宁", "川", "挂", "新", "晋", "桂", "民",
    "沪", "津", "浙", "渝", "港", "湘", "琼", "甘", "皖", "粤", "航", "苏",
    "蒙", "藏", "警", "豫", "贵", "赣", "辽", "鄂", "闽", "陕", "青", "鲁",
    "黑", "领", "使", "澳",
]
TOK2ID = {t: i for i, t in enumerate(TOKENS) if t}


def encode_text(text):
    ids = []
    for ch in text:
        if ch in TOK2ID:
            ids.append(TOK2ID[ch])
        else:
            return None
    return ids if 5 <= len(ids) <= 9 else None


def greedy_decode(logits):
    # logits: [T, C]
    idx = np.argmax(logits, axis=-1)
    out = []
    prev = -1
    for i in idx:
        if i != 0 and i != prev and i < len(TOKENS):
            out.append(TOKENS[i])
        prev = i
    return "".join(out)


def prep_160x48(bgr, is_double=False):
    h, w = bgr.shape[:2]
    if (h, w) == (48, 160):
        canvas = bgr
    elif (h, w) == (96, 96):
        # v26_color5_pack.tar crops were saved at 96x96; restore plate aspect ratio before 160x48
        if is_double:
            bgr_rect = cv2.resize(bgr, (110, 55))
            up = bgr_rect[0 : max(1, 55 * 5 // 12), :]
            down = bgr_rect[55 // 3 :, :]
            up = cv2.resize(up, (down.shape[1], down.shape[0]))
            bgr = cv2.hconcat([up, down])
            rw = min(160, max(1, int(np.ceil(48 * (bgr.shape[1] / bgr.shape[0])))))
            canvas = np.full((48, 160, 3), 128, dtype=np.uint8)
            canvas[:, :rw] = cv2.resize(bgr, (rw, 48))
        else:
            canvas = cv2.resize(bgr, (160, 48))
    else:
        if is_double:
            up = bgr[0 : max(1, h * 5 // 12), :]
            down = bgr[h // 3 :, :]
            up = cv2.resize(up, (down.shape[1], down.shape[0]))
            bgr = cv2.hconcat([up, down])
            h, w = bgr.shape[:2]
        rw = min(160, max(1, int(np.ceil(48 * (w / max(1, h))))))
        canvas = np.full((48, 160, 3), 128, dtype=np.uint8)
        canvas[:, :rw] = cv2.resize(bgr, (rw, 48))
    return (canvas.astype(np.float32) - 127.5) / 127.5


class PlateOCRDataset(Dataset):
    def __init__(self, samples, augment=False):
        self.samples = samples
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        bgr = cv2.imread(s["abs_path"])
        if bgr is None:
            bgr = np.full((48, 160, 3), 128, dtype=np.uint8)
        if self.augment:
            alpha = random.uniform(0.75, 1.25)
            beta = random.uniform(-20, 20)
            bgr = np.clip(bgr.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
            bh, bw = bgr.shape[:2]
            # v3.0: steep perspective/affine slant + motion blur + low-res downscale
            if random.random() < 0.35 and bw >= 16 and bh >= 12:
                dx = bw * random.uniform(-0.08, 0.08)
                dy = bh * random.uniform(-0.10, 0.10)
                src_p = np.float32([[0, 0], [bw - 1, 0], [bw - 1, bh - 1], [0, bh - 1]])
                dst_p = np.float32([[max(0, dx), max(0, dy)], [min(bw - 1, bw - 1 + dx), max(0, -dy)],
                                    [min(bw - 1, bw - 1 - dx), min(bh - 1, bh - 1 + dy)], [max(0, -dx), min(bh - 1, bh - 1 - dy)]])
                M = cv2.getPerspectiveTransform(src_p, dst_p)
                bgr = cv2.warpPerspective(bgr, M, (bw, bh), borderMode=cv2.BORDER_REPLICATE)
            if random.random() < 0.25 and bw >= 24:
                scale_d = random.uniform(0.45, 0.75)
                sm = cv2.resize(bgr, (max(12, int(bw * scale_d)), max(8, int(bh * scale_d))), interpolation=cv2.INTER_LINEAR)
                bgr = cv2.resize(sm, (bw, bh), interpolation=cv2.INTER_LINEAR)
            if random.random() < 0.20:
                k = random.choice([3, 5])
                kern = np.zeros((k, k), dtype=np.float32)
                kern[k // 2, :] = 1.0 / k
                bgr = cv2.filter2D(bgr, -1, kern)
        x = prep_160x48(bgr, is_double=s.get("is_double", False))
        # HWC BGR -> CHW
        x = np.transpose(x, (2, 0, 1)).astype(np.float32)
        return torch.from_numpy(x), torch.tensor(s["ids"], dtype=torch.long), s["text"]


def collate_fn(batch):
    xs, ys, txts = zip(*batch)
    xs = torch.stack(xs, 0)
    lens = torch.tensor([len(y) for y in ys], dtype=torch.long)
    targets = torch.cat(ys, 0)
    return xs, targets, lens, list(txts)


def make_dynamic_batch_onnx(src_onnx, dst_onnx):
    m = onnx.load(src_onnx)
    # Set batch dim of inputs/outputs to dynamic "N"
    for inp in m.graph.input:
        if inp.type.tensor_type.shape.dim:
            inp.type.tensor_type.shape.dim[0].dim_param = "N"
    for out in m.graph.output:
        if out.type.tensor_type.shape.dim:
            out.type.tensor_type.shape.dim[0].dim_param = "N"
    # Find shape inputs of Reshape nodes and replace leading 1 with -1 (if no -1) or 0 (copy input dim0)
    reshape_shape_names = {n.input[1] for n in m.graph.node if n.op_type == "Reshape" and len(n.input) >= 2}
    def patch_arr(arr):
        if arr.ndim == 1 and len(arr) >= 2 and arr[0] == 1:
            arr[0] = 0 if (-1 in arr) else -1
            return True
        return False
    for init in m.graph.initializer:
        if init.name in reshape_shape_names and init.data_type == onnx.TensorProto.INT64:
            arr = onnx.numpy_helper.to_array(init).copy()
            if patch_arr(arr):
                init.CopyFrom(onnx.numpy_helper.from_array(arr, init.name))
    for n in m.graph.node:
        if n.op_type == "Constant" and n.output[0] in reshape_shape_names:
            for attr in n.attribute:
                if attr.name == "value" and attr.t.data_type == onnx.TensorProto.INT64:
                    arr = onnx.numpy_helper.to_array(attr.t).copy()
                    if patch_arr(arr):
                        attr.t.CopyFrom(onnx.numpy_helper.from_array(arr, attr.t.name))
    onnx.save(m, dst_onnx)
    sess = ort.InferenceSession(dst_onnx, providers=["CPUExecutionProvider"])
    y = sess.run(None, {"data": np.zeros((4, 3, 48, 160), dtype=np.float32)})[0]
    print("Dynamic-batch ONNX verified! batch=4 out shape:", y.shape, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_onnx", required=True)
    ap.add_argument("--real_dir", required=True)
    ap.add_argument("--extra_real_dir", default="")
    ap.add_argument("--synth_dir", required=True)
    ap.add_argument("--out_onnx", required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max_jing_real", type=int, default=800)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, flush=True)

    # Load real samples from manifest.json
    real_man = json.load(open(os.path.join(args.real_dir, "manifest.json"), encoding="utf-8"))["samples"]
    train_samples, val_samples = [], []
    jing_cnt = 0
    for s in real_man:
        txt = (s.get("text") or "").strip()
        ids = encode_text(txt)
        if not ids:
            continue
        p = os.path.join(args.real_dir, s["path"])
        if not os.path.exists(p):
            continue
        rec = {"abs_path": p, "text": txt, "ids": ids, "is_double": (s.get("layer") == "double"), "src": "real"}
        if s.get("split") in ("val", "holdout"):
            val_samples.append(rec)
        else:
            if txt[0] == "京":
                jing_cnt += 1
                if jing_cnt > args.max_jing_real:
                    continue
            train_samples.append(rec)

    # Load optional extra real dataset (e.g. CBLPRD-330k subset)
    if args.extra_real_dir and os.path.exists(os.path.join(args.extra_real_dir, "manifest.json")):
        ex_man = json.load(open(os.path.join(args.extra_real_dir, "manifest.json"), encoding="utf-8"))["samples"]
        ex_tr = 0
        for s in ex_man:
            txt = (s.get("text") or "").strip()
            ids = encode_text(txt)
            if not ids:
                continue
            p = os.path.join(args.extra_real_dir, s["path"])
            if not os.path.exists(p):
                continue
            rec = {"abs_path": p, "text": txt, "ids": ids, "is_double": (s.get("layer") == "double"), "src": "cblprd"}
            if s.get("split") == "val":
                val_samples.append(rec)
            else:
                train_samples.append(rec)
                ex_tr += 1
        print(f"Loaded extra_real_dir: train={ex_tr}", flush=True)

    # Load balanced synthetic samples
    syn_man = json.load(open(os.path.join(args.synth_dir, "synth_manifest.json"), encoding="utf-8"))
    for s in syn_man:
        txt = s["text"].strip()
        ids = encode_text(txt)
        if not ids:
            continue
        p = os.path.join(args.synth_dir, s["path"])
        # Synth images are already 160x48 (with double already merged)
        train_samples.append({"abs_path": p, "text": txt, "ids": ids, "is_double": False, "src": "synth"})

    # Compute province-balanced sampling weights (real gets 4x boost over synth, cap oversampling)
    prov_counts = Counter(s["text"][0] for s in train_samples)
    weights = []
    for s in train_samples:
        c = prov_counts[s["text"][0]]
        w = 1.0 / min(max(1, c), 300)
        if s["src"] in ("real", "cblprd"):
            w *= 4.0
        weights.append(w)

    print(f"Train={len(train_samples)} (provinces={len(prov_counts)}), Val/Holdout={len(val_samples)}", flush=True)

    tr_ds = PlateOCRDataset(train_samples, augment=True)
    va_ds = PlateOCRDataset(val_samples, augment=False)
    sampler = WeightedRandomSampler(weights, num_samples=len(train_samples), replacement=True)
    tr_dl = DataLoader(tr_ds, batch_size=args.batch_size, sampler=sampler, collate_fn=collate_fn, num_workers=2)
    va_dl = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=2)

    dyn_onnx = os.path.join(os.path.dirname(args.out_onnx), "_dyn_base.onnx")
    make_dynamic_batch_onnx(args.base_onnx, dyn_onnx)
    model = convert(dyn_onnx).to(device)
    with torch.no_grad():
        dummy = torch.zeros(1, 3, 48, 160, device=device)
        out_d = model(dummy)
        print("Model output shape:", tuple(out_d.shape), flush=True)

    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    params = list(model.named_parameters())
    n_tot = len(params)
    head_params = [p for i, (_, p) in enumerate(params) if i >= int(n_tot * 0.7)]
    body_params = [p for i, (_, p) in enumerate(params) if i < int(n_tot * 0.7)]
    opt = torch.optim.AdamW([
        {"params": body_params, "lr": args.lr * 0.25},
        {"params": head_params, "lr": args.lr * 2.0},
    ], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    def eval_val(tag):
        model.eval()
        ok = n = ok_nj = n_nj = 0
        with torch.no_grad():
            for xs, _, _, txts in va_dl:
                out = model(xs.to(device)).cpu().numpy()
                for i, gt in enumerate(txts):
                    pred = greedy_decode(out[i])
                    hit = int(pred == gt)
                    ok += hit
                    n += 1
                    if gt[0] != "京":
                        ok_nj += hit
                        n_nj += 1
        acc = ok / max(1, n)
        acc_nj = ok_nj / max(1, n_nj)
        print(f"{tag} val_exact={ok}/{n} ({acc*100:.2f}%) | non_jing={ok_nj}/{n_nj} ({acc_nj*100:.2f}%)", flush=True)
        return acc, acc_nj

    base_acc, base_nj = eval_val("Epoch 00 (base)")
    best_score = -1.0
    best_acc = base_acc
    best_state = None
    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss = 0.0
        for xs, targets, lens, _ in tr_dl:
            xs, targets, lens = xs.to(device), targets.to(device), lens.to(device)
            logits = model(xs)  # [B, T, C]
            if logits.min() >= 0.0 and torch.allclose(logits.sum(dim=-1), torch.ones_like(logits[..., 0]), atol=1e-2):
                log_p = torch.log(logits.clamp(min=1e-7))
            else:
                log_p = F.log_softmax(logits, dim=-1)
            log_p_tbc = log_p.permute(1, 0, 2)  # [T, B, C]
            in_lens = torch.full((xs.size(0),), log_p.size(1), dtype=torch.long, device=device)
            loss = ctc(log_p_tbc, targets, in_lens, lens)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot_loss += loss.item()
        sched.step()

        acc, acc_nj = eval_val(f"Epoch {ep:02d}/{args.epochs} loss={tot_loss/len(tr_dl):.4f}")
        score = 0.4 * acc + 0.6 * acc_nj
        if score >= best_score:
            best_score = score
            best_acc = acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval().cpu()
    dummy_cpu = torch.zeros(1, 3, 48, 160)
    torch.onnx.export(
        model, dummy_cpu, args.out_onnx,
        input_names=["data"], output_names=["output"],
        opset_version=13, do_constant_folding=True, dynamo=False,
    )
    sess = ort.InferenceSession(args.out_onnx, providers=["CPUExecutionProvider"])
    y = sess.run(None, {"data": dummy_cpu.numpy()})[0]
    print(f"Exported {args.out_onnx} OK! ORT out shape={y.shape}, best_val_acc={best_acc*100:.2f}%", flush=True)


if __name__ == "__main__":
    main()
