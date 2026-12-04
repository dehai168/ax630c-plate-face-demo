#!/usr/bin/env python3
"""
v2.9 Plate Detector (y5fu 384x640, 4-corner keypoints + 2-cls single/double) Fine-Tuning Script.
Loads models/onnx/plate_det_y5fu_384x640.onnx via onnx2torch, fine-tunes on Label Studio
full-scene packs (v29_det_pack.tar), and exports plate_det_v29.onnx with exact [1,45,H/s,W/s] heads.
"""
import argparse
import json
import math
import os
import random
import tarfile

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnx2torch import convert
from onnx2torch.node_converters.reshape import OnnxReshape
from torch.utils.data import DataLoader, Dataset

# Allow batch > 1 on ShuffleNetV2 Reshape nodes that hardcode N=1 in ONNX
_orig_do_reshape = OnnxReshape._do_reshape


def _patched_do_reshape(input_tensor, shape):
    if shape.numel() >= 2 and shape[0].item() == 1 and input_tensor.shape[0] != 1:
        shape = shape.clone()
        shape[0] = input_tensor.shape[0]
    return _orig_do_reshape(input_tensor, shape)


OnnxReshape._do_reshape = staticmethod(_patched_do_reshape)

ANCHORS = [
    [(4.0, 5.0), (8.0, 10.0), (13.0, 16.0)],       # stride 8
    [(23.0, 29.0), (43.0, 55.0), (73.0, 105.0)],   # stride 16
    [(146.0, 217.0), (231.0, 300.0), (335.0, 433.0)],  # stride 32
]
STRIDES = [8, 16, 32]
BALANCE = [4.0, 1.0, 0.4]
IN_W, IN_H = 640, 384


def letterbox_with_kps(bgr, plates, dst_w=IN_W, dst_h=IN_H, augment=False):
    ih, iw = bgr.shape[:2]
    r = min(dst_w / iw, dst_h / ih)
    if augment:
        r *= random.uniform(0.65, 1.18)
    nw, nh = max(8, int(round(iw * r))), max(8, int(round(ih * r)))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)

    if augment:
        max_px = max(0, dst_w - nw)
        max_py = max(0, dst_h - nh)
        px = random.randint(-max(0, nw // 8), max(0, dst_w - nw + nw // 8)) if nw >= dst_w else random.randint(0, max_px)
        py = random.randint(-max(0, nh // 8), max(0, dst_h - nh + nh // 8)) if nh >= dst_h else random.randint(0, max_py)
    else:
        px = (dst_w - nw) // 2
        py = (dst_h - nh) // 2

    canvas = np.zeros((dst_h, dst_w, 3), dtype=np.uint8)
    # Copy overlapping region safely
    sx0 = max(0, -px)
    sy0 = max(0, -py)
    dx0 = max(0, px)
    dy0 = max(0, py)
    cw = min(nw - sx0, dst_w - dx0)
    ch = min(nh - sy0, dst_h - dy0)
    if cw > 0 and ch > 0:
        canvas[dy0 : dy0 + ch, dx0 : dx0 + cw] = resized[sy0 : sy0 + ch, sx0 : sx0 + cw]

    if augment:
        # Mild brightness / contrast / HSV jitter
        if random.random() < 0.7:
            hsv = cv2.cvtColor(canvas, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.7, 1.3), 0, 255)
            hsv[:, :, 2] = np.clip(hsv[:, :, 2] * random.uniform(0.65, 1.3), 0, 255)
            canvas = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        if random.random() < 0.2:
            k = random.choice([3, 5])
            canvas = cv2.GaussianBlur(canvas, (k, k), 0)

    out_targets = []
    for pl in plates:
        kps = np.array(pl["kps"], dtype=np.float32) * r + np.array([px, py], dtype=np.float32)
        x0, y0 = kps[:, 0].min(), kps[:, 1].min()
        x1, y1 = kps[:, 0].max(), kps[:, 1].max()
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        bw, bh = x1 - x0, y1 - y0
        if bw < 6 or bh < 4:
            continue
        if cx < 0 or cx >= dst_w or cy < 0 or cy >= dst_h:
            continue
        out_targets.append({
            "box": [cx, cy, bw, bh],
            "kps": kps.reshape(-1).tolist(),  # 8 floats in [0..640, 0..384]
            "cls": int(pl["cls"]),
        })

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return rgb.transpose(2, 0, 1), out_targets


class DetPackDataset(Dataset):
    def __init__(self, root_dir, items, augment=False):
        self.root_dir = root_dir
        self.items = items
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        p = os.path.join(self.root_dir, it["image"])
        bgr = cv2.imread(p)
        if bgr is None:
            bgr = np.zeros((IN_H, IN_W, 3), dtype=np.uint8)
        img, targets = letterbox_with_kps(bgr, it["plates"], augment=self.augment)
        return torch.from_numpy(img), targets


def collate_fn(batch):
    imgs = torch.stack([b[0] for b in batch], 0)
    tgts = []
    for bi, (_, tlist) in enumerate(batch):
        for t in tlist:
            tgts.append([bi, t["cls"], *t["box"], *t["kps"]])
    if tgts:
        tgts_t = torch.tensor(tgts, dtype=torch.float32)
    else:
        tgts_t = torch.zeros((0, 14), dtype=torch.float32)
    return imgs, tgts_t


def bbox_ciou(box1, box2, eps=1e-7):
    # box1, box2: [N, 4] (cx, cy, w, h)
    b1_x1, b1_x2 = box1[:, 0] - box1[:, 2] / 2, box1[:, 0] + box1[:, 2] / 2
    b1_y1, b1_y2 = box1[:, 1] - box1[:, 3] / 2, box1[:, 1] + box1[:, 3] / 2
    b2_x1, b2_x2 = box2[:, 0] - box2[:, 2] / 2, box2[:, 0] + box2[:, 2] / 2
    b2_y1, b2_y2 = box2[:, 1] - box2[:, 3] / 2, box2[:, 1] + box2[:, 3] / 2

    inter = (torch.min(b1_x2, b2_x2) - torch.max(b1_x1, b2_x1)).clamp(0) * (
        torch.min(b1_y2, b2_y2) - torch.max(b1_y1, b2_y1)
    ).clamp(0)
    w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1 + eps
    w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1 + eps
    union = w1 * h1 + w2 * h2 - inter + eps
    iou = inter / union
    cw = torch.max(b1_x2, b2_x2) - torch.min(b1_x1, b2_x1)
    ch = torch.max(b1_y2, b2_y2) - torch.min(b1_y1, b2_y1)
    c2 = cw ** 2 + ch ** 2 + eps
    rho2 = ((b2_x1 + b2_x2 - b1_x1 - b1_x2) ** 2 + (b2_y1 + b2_y2 - b1_y1 - b1_y2) ** 2) / 4
    v = (4 / (math.pi ** 2)) * torch.pow(torch.atan(w2 / h2) - torch.atan(w1 / h1), 2)
    with torch.no_grad():
        alpha = v / (v - iou + (1 + eps))
    return iou - (rho2 / c2 + v * alpha)


def compute_loss(preds, targets, device):
    # preds: list of 3 tensors [B, 45, gh, gw] ordered stride 8, 16, 32
    preds = sorted(preds, key=lambda x: x.shape[2] * x.shape[3], reverse=True)
    bce_obj = nn.BCEWithLogitsLoss()
    bce_cls = nn.BCEWithLogitsLoss()
    lbox = torch.zeros(1, device=device)
    lobj = torch.zeros(1, device=device)
    lcls = torch.zeros(1, device=device)
    lkpt = torch.zeros(1, device=device)

    nt = targets.shape[0]
    for lvl, p in enumerate(preds):
        B, _, gh, gw = p.shape
        stride = STRIDES[lvl]
        p = p.view(B, 3, 15, gh, gw).permute(0, 1, 3, 4, 2).contiguous()  # [B, 3, gh, gw, 15]
        tobj = torch.zeros((B, 3, gh, gw), dtype=p.dtype, device=device)

        if nt > 0:
            anchors_px = torch.tensor(ANCHORS[lvl], dtype=torch.float32, device=device)  # [3, 2]
            anchors_grid = anchors_px / stride
            # targets in grid coords
            t_g = targets.clone()
            t_g[:, 2:6] /= stride
            t_g[:, 6:14] /= stride

            # match anchors: [3, nt]
            r_wh = t_g[None, :, 4:6] / anchors_grid[:, None, :]
            j = torch.max(r_wh, 1.0 / r_wh.clamp(min=1e-4)).max(2)[0] < 4.0  # [3, nt]

            a_idx = torch.arange(3, device=device).view(3, 1).repeat(1, nt)[j]
            t_sel = t_g.unsqueeze(0).repeat(3, 1, 1)[j]  # [M, 14]
            if t_sel.shape[0] > 0:
                gxy = t_sel[:, 2:4]
                gxi = torch.stack([gw - gxy[:, 0], gh - gxy[:, 1]], 1)
                off = torch.tensor([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1]], device=device, dtype=torch.float32)
                j_cell = ((gxy % 1.0 < 0.5) & (gxy > 1.0)).T
                k_cell = ((gxi % 1.0 < 0.5) & (gxi > 1.0)).T
                mask = torch.cat([torch.ones_like(j_cell[:1]), j_cell, k_cell], 0)  # [5, M]
                t_rep = t_sel.repeat(5, 1, 1)[mask]
                a_rep = a_idx.repeat(5, 1)[mask]
                offsets = (torch.zeros_like(gxy)[None] + off[:, None, :])[mask]

                b_i = t_rep[:, 0].long()
                c_i = t_rep[:, 1].long()
                gx_i = (t_rep[:, 2] - offsets[:, 0]).long().clamp(0, gw - 1)
                gy_i = (t_rep[:, 3] - offsets[:, 1]).long().clamp(0, gh - 1)

                ps = p[b_i, a_rep, gy_i, gx_i]  # [K, 15]
                pxy = ps[:, 0:2].sigmoid() * 2.0 - 0.5
                pwh = (ps[:, 2:4].sigmoid() * 2.0) ** 2 * anchors_grid[a_rep]
                pbox = torch.cat([pxy, pwh], 1)
                tbox_xy = t_rep[:, 2:4] - torch.stack([gx_i.float(), gy_i.float()], 1)
                tbox = torch.cat([tbox_xy, t_rep[:, 4:6]], 1)
                ciou = bbox_ciou(pbox, tbox)
                lbox += (1.0 - ciou).mean()

                # Objectness target = detached CIoU
                score_iou = ciou.detach().clamp(0).type(tobj.dtype)
                tobj[b_i, a_rep, gy_i, gx_i] = score_iou

                # Class BCE (2 classes: single=0, double=1)
                tcls = torch.zeros_like(ps[:, 13:15])
                tcls[torch.arange(ps.shape[0], device=device), c_i] = 1.0
                lcls += bce_cls(ps[:, 13:15], tcls)

                # Keypoints: raw_k * aw + gx_i*stride == gt_kx => raw_k = (gt_kx_px - gx_i*stride)/aw
                aw_ah = anchors_px[a_rep].repeat(1, 4)  # [K, 8]
                grid_px = torch.stack([gx_i.float(), gy_i.float()], 1).repeat(1, 4) * stride
                gt_kps_px = t_rep[:, 6:14] * stride
                tkps_raw = (gt_kps_px - grid_px) / aw_ah
                lkpt += F.smooth_l1_loss(ps[:, 5:13], tkps_raw, beta=0.1)

        lobj += bce_obj(p[..., 4], tobj) * BALANCE[lvl]

    loss = 0.05 * lbox + 1.0 * lobj + 0.5 * lcls + 1.50 * lkpt
    return loss, torch.cat([lbox, lobj, lcls, lkpt, loss]).detach()


@torch.no_grad()
def eval_recall(model, val_loader, device, conf_thr=0.35):
    model.eval()
    total_gt = 0
    matched = 0
    cls_ok = 0
    kpt_errs = []
    obj_logit_thr = -math.log(1.0 / conf_thr - 1.0)
    for imgs, tgts in val_loader:
        imgs = imgs.to(device)
        preds = sorted(model(imgs), key=lambda x: x.shape[2] * x.shape[3], reverse=True)
        B = imgs.shape[0]
        for bi in range(B):
            gt_b = tgts[tgts[:, 0] == bi]
            if gt_b.shape[0] == 0:
                continue
            total_gt += gt_b.shape[0]
            dets = []
            for lvl, out in enumerate(preds):
                stride = STRIDES[lvl]
                _, _, gh, gw = out.shape
                arr = out[bi].view(3, 15, gh, gw)
                ys, xs = torch.where(arr[:, 4].max(0)[0] >= obj_logit_thr)
                for y, x in zip(ys.tolist(), xs.tolist()):
                    for a in range(3):
                        obj = float(torch.sigmoid(arr[a, 4, y, x]))
                        c0, c1 = float(arr[a, 13, y, x]), float(arr[a, 14, y, x])
                        bc = 0 if c0 >= c1 else 1
                        sc = obj * float(torch.sigmoid(arr[a, 13 + bc, y, x]))
                        if sc < conf_thr:
                            continue
                        aw, ah = ANCHORS[lvl][a]
                        cx = (float(torch.sigmoid(arr[a, 0, y, x])) * 2 - 0.5 + x) * stride
                        cy = (float(torch.sigmoid(arr[a, 1, y, x])) * 2 - 0.5 + y) * stride
                        bw = (float(torch.sigmoid(arr[a, 2, y, x])) * 2) ** 2 * aw
                        bh = (float(torch.sigmoid(arr[a, 3, y, x])) * 2) ** 2 * ah
                        kps = []
                        for k in range(4):
                            kps.append(float(arr[a, 5 + 2 * k, y, x]) * aw + x * stride)
                            kps.append(float(arr[a, 5 + 2 * k + 1, y, x]) * ah + y * stride)
                        dets.append((sc, bc, [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], kps))
            for g in gt_b:
                gc = int(g[1].item())
                gx, gy, gw_, gh_ = g[2:6].tolist()
                gbox = [gx - gw_ / 2, gy - gh_ / 2, gx + gw_ / 2, gy + gh_ / 2]
                best_iou, best_d = 0.0, None
                for sc, bc, dbox, kps in dets:
                    ix1, iy1 = max(gbox[0], dbox[0]), max(gbox[1], dbox[1])
                    ix2, iy2 = min(gbox[2], dbox[2]), min(gbox[3], dbox[3])
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    uni = gw_ * gh_ + (dbox[2] - dbox[0]) * (dbox[3] - dbox[1]) - inter
                    iou = inter / uni if uni > 0 else 0.0
                    if iou > best_iou:
                        best_iou, best_d = iou, (bc, kps)
                if best_iou >= 0.45 and best_d is not None:
                    matched += 1
                    if best_d[0] == gc:
                        cls_ok += 1
                    kpt_errs.append(float(np.mean(np.abs(np.array(best_d[1]) - g[6:14].numpy()))))
    rec = matched / max(1, total_gt)
    cacc = cls_ok / max(1, matched)
    kerr = float(np.mean(kpt_errs)) if kpt_errs else 99.0
    return rec, cacc, kerr, matched, total_gt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_onnx", required=True)
    ap.add_argument("--det_dir", required=True)
    ap.add_argument("--extra_det_dir", default="")
    ap.add_argument("--ccpd_dir", default="")
    ap.add_argument("--out_onnx", required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--freeze_ratio", type=float, default=0.55)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(os.path.join(a.det_dir, "manifest.json"), "r", encoding="utf-8") as f:
        items = json.load(f)

    random.seed(42)
    p11 = [it for it in items if it.get("source") == "p11"]
    p7 = [it for it in items if it.get("source") != "p11"]
    random.shuffle(p11)
    random.shuffle(p7)
    n_v11 = max(1, int(len(p11) * 0.15))
    n_v7 = max(1, int(len(p7) * 0.15))
    val_ls = p11[:n_v11] + p7[:n_v7]

    p12_train, p12_val = [], []
    if a.extra_det_dir and os.path.exists(os.path.join(a.extra_det_dir, "manifest.json")):
        with open(os.path.join(a.extra_det_dir, "manifest.json"), "r", encoding="utf-8") as f:
            e_items = json.load(f)
        random.shuffle(e_items)
        n_v12 = max(1, int(len(e_items) * 0.15))
        p12_val = e_items[:n_v12]
        p12_train = e_items[n_v12:]

    ccpd_train, ccpd_val = [], []
    if a.ccpd_dir and os.path.exists(os.path.join(a.ccpd_dir, "manifest.json")):
        with open(os.path.join(a.ccpd_dir, "manifest.json"), "r", encoding="utf-8") as f:
            c_items = json.load(f)
        random.shuffle(c_items)
        ccpd_val = c_items[:200]
        ccpd_train = c_items[200:]

    datasets_tr = [DetPackDataset(a.det_dir, p11[n_v11:] * 4 + p7[n_v7:] * 2, augment=True)]
    if p12_train:
        datasets_tr.append(DetPackDataset(a.extra_det_dir, p12_train * 4, augment=True))
    if ccpd_train:
        datasets_tr.append(DetPackDataset(a.ccpd_dir, ccpd_train, augment=True))
    tr_ds = datasets_tr[0] if len(datasets_tr) == 1 else torch.utils.data.ConcatDataset(datasets_tr)
    print(f"Dataset: train={len(tr_ds)} (p11x4={len(p11[n_v11:])*4}, p7x2={len(p7[n_v7:])*2}, p12x4={len(p12_train)*4}, ccpd={len(ccpd_train)}), val_ls={len(val_ls)}, val_p12={len(p12_val)}, val_ccpd={len(ccpd_val)}")

    tr_loader = DataLoader(tr_ds, batch_size=a.batch_size, shuffle=True, num_workers=2, collate_fn=collate_fn)
    va_ls_loader = DataLoader(DetPackDataset(a.det_dir, val_ls, augment=False), batch_size=a.batch_size, shuffle=False, num_workers=2, collate_fn=collate_fn)
    va_p12_loader = DataLoader(DetPackDataset(a.extra_det_dir, p12_val, augment=False), batch_size=a.batch_size, shuffle=False, num_workers=2, collate_fn=collate_fn) if p12_val else None
    va_ccpd_loader = DataLoader(DetPackDataset(a.ccpd_dir, ccpd_val, augment=False), batch_size=a.batch_size, shuffle=False, num_workers=2, collate_fn=collate_fn) if ccpd_val else None

    om = onnx.load(a.base_onnx)
    model = convert(om).to(device)
    params_all = list(model.parameters())
    n_freeze = int(len(params_all) * a.freeze_ratio)
    for i, p in enumerate(params_all):
        if i < n_freeze:
            p.requires_grad = False
    print(f"Froze {n_freeze}/{len(params_all)} backbone parameter tensors (freeze_ratio={a.freeze_ratio})")

    rec0, cacc0, kerr0, m0, tot0 = eval_recall(model, va_ls_loader, device)
    prec0 = eval_recall(model, va_p12_loader, device)[0] if va_p12_loader else 1.0
    crec0 = eval_recall(model, va_ccpd_loader, device)[0] if va_ccpd_loader else 1.0
    print(f"Base val_ls={rec0:.4f} ({m0}/{tot0}) layer={cacc0:.4f} kpt_L1={kerr0:.2f}px | val_p12={prec0:.4f} | val_ccpd={crec0:.4f}", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=a.lr * 0.05)

    best_score = 0.4 * rec0 + 0.3 * prec0 + 0.3 * crec0 + 0.1 * cacc0 - 0.02 * kerr0
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    for ep in range(1, a.epochs + 1):
        model.train()
        tot_loss = 0.0
        for imgs, tgts in tr_loader:
            imgs, tgts = imgs.to(device), tgts.to(device)
            opt.zero_grad()
            preds = model(imgs)
            loss, _ = compute_loss(preds, tgts, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            tot_loss += float(loss.item())
        sched.step()

        if ep % 2 == 0 or ep == a.epochs:
            rec, cacc, kerr, m, tot = eval_recall(model, va_ls_loader, device)
            prec = eval_recall(model, va_p12_loader, device)[0] if va_p12_loader else 1.0
            crec = eval_recall(model, va_ccpd_loader, device)[0] if va_ccpd_loader else 1.0
            sc = 0.4 * rec + 0.3 * prec + 0.3 * crec + 0.1 * cacc - 0.02 * kerr
            print(f"Ep {ep:02d}/{a.epochs}: loss={tot_loss/len(tr_loader):.4f} | val_ls={rec:.4f} ({m}/{tot}) layer={cacc:.4f} kpt_L1={kerr:.2f}px | val_p12={prec:.4f} | val_ccpd={crec:.4f}", flush=True)
            if sc >= best_score:
                best_score = sc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    model_cpu = model.cpu()
    dummy = torch.randn(1, 3, IN_H, IN_W)
    torch.onnx.export(
        model_cpu,
        dummy,
        a.out_onnx,
        input_names=["images"],
        output_names=["p8", "p16", "p32"],
        opset_version=13,
        do_constant_folding=True,
        dynamo=False,
    )
    # Verify ONNX vs PyTorch parity
    sess = ort.InferenceSession(a.out_onnx, providers=["CPUExecutionProvider"])
    x = np.random.rand(1, 3, IN_H, IN_W).astype(np.float32)
    o_ort = sess.run(None, {"images": x})
    with torch.no_grad():
        o_pt = model_cpu(torch.from_numpy(x))
    diffs = [float(np.max(np.abs(a_ - b_.numpy()))) for a_, b_ in zip(o_ort, o_pt)]
    print(f"Exported {a.out_onnx}, ONNX parity max_diff={max(diffs):.2e}", flush=True)


if __name__ == "__main__":
    main()
