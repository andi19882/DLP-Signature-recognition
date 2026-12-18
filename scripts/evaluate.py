# -*- coding: utf-8 -*-
"""
评测脚本
========
在指定数据集上评测训练好的模型：
  - 合成签名测试集（签名识别 CER / 整名准确率）
  - HWDB 测试集（通用手写识别 CER）
  - 按姓名长度分组的准确率
  - 输出错误样例

用法：
  py scripts/evaluate.py --model transformer --ckpt models/run/best.pt \
      --syn-test data/synthetic_test --hwdb-test data/hwdb/data/test.parquet --out outputs/eval.json
"""
import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

import data_utils as du
import model as M
from train import ctc_greedy_decode, ids_to_text, compute_metrics, edit_distance


@torch.no_grad()
def evaluate_set(model, loader, device, model_type, vocab_size, i2c, beam=0):
    preds, targets = [], []
    for imgs, labs, texts in loader:
        imgs = imgs.to(device, non_blocking=True)
        if model_type == "transformer":
            if beam > 1:
                for b in range(imgs.size(0)):
                    beams = model.beam_decode(imgs[b:b + 1], beam_size=beam)
                    toks, _, _ = beams[0]
                    preds.append(ids_to_text(toks, i2c))
            else:
                ids = model.greedy_decode(imgs)
                for row in ids:
                    preds.append(ids_to_text(row.tolist(), i2c))
        else:
            logits = model(imgs)
            lp = logits.log_softmax(-1)
            for b in range(imgs.size(0)):
                preds.append(ids_to_text(ctc_greedy_decode(lp[b], blank=vocab_size), i2c))
        targets.extend(texts)
    return preds, targets


def group_metrics(preds, targets, attrs, group_key):
    """按 attrs[group_key] 分组统计 CER/整句准确率。"""
    groups = {}
    for p, t, a in zip(preds, targets, attrs):
        k = str(a.get(group_key, "?"))
        g = groups.setdefault(k, {"n": 0, "ed": 0, "len": 0, "hit": 0})
        g["n"] += 1
        g["ed"] += edit_distance(p, t)
        g["len"] += max(1, len(t))
        g["hit"] += (p == t)
    out = {}
    for k, g in sorted(groups.items()):
        out[k] = {"n": g["n"], "cer": round(g["ed"] / g["len"], 4),
                  "exact_acc": round(g["hit"] / g["n"], 4)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["crnn", "transformer"], required=True)
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--syn-test", type=str, default="data/synthetic_test")
    ap.add_argument("--syn-test-hard", type=str, default="data/synthetic_test_hard")
    ap.add_argument("--hwdb-test", type=str, default="data/hwdb/data/test.parquet")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out", type=str, default="outputs/eval_results.json")
    ap.add_argument("--max-samples", type=int, default=0, help="每集最多评测样本数，0=全部")
    ap.add_argument("--beam", type=int, default=0, help="beam search 宽度（>1 启用，transformer 有效）")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device)
    c2i = ckpt["vocab"]
    i2c = {i: c for c, i in c2i.items()}
    V = len(c2i)

    model = M.CNNTransformer(V) if args.model == "transformer" else M.CRNN(V)
    model.load_state_dict(ckpt["model"])
    model = model.to(device).eval()
    print(f"checkpoint epoch={ckpt.get('epoch')}")

    results = {}
    sets = [("synthetic_test", du.SignatureDataset(args.syn_test, c2i))]
    if os.path.exists(args.syn_test_hard):
        sets.append(("synthetic_test_hard", du.SignatureDataset(args.syn_test_hard, c2i)))
    sets.append(("hwdb_test", du.HWDBDataset(args.hwdb_test, c2i)))
    for name, ds in sets:
        n = len(ds)
        if args.max_samples:
            ds = torch.utils.data.Subset(ds, range(0, min(n, args.max_samples)))
        attrs = None
        if name.startswith("synthetic"):
            src = args.syn_test if name == "synthetic_test" else args.syn_test_hard
            attrs = du.SignatureDataset(src, c2i).attrs()
            if args.max_samples:
                attrs = attrs[: min(n, args.max_samples)]
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=2, pin_memory=True, collate_fn=du.collate_ocr)
        preds, targets = evaluate_set(model, loader, device, args.model, V, i2c, beam=args.beam)
        cer, acc = compute_metrics(preds, targets)

        # 按长度分组
        by_len = {}
        for p, t in zip(preds, targets):
            l = len(t)
            by_len.setdefault(l, [0, 0, 0])  # [count, ed_sum, len_sum]
            by_len[l][0] += 1
            by_len[l][1] += edit_distance(p, t)
            by_len[l][2] += max(1, l)
        len_stats = {str(l): {"n": v[0], "cer": round(v[1] / v[2], 4)} for l, v in sorted(by_len.items())}

        # 错误样例
        errors = [{"pred": p, "target": t}
                  for p, t in zip(preds, targets) if p != t][:30]

        entry = {"n": len(preds), "cer": round(cer, 4), "exact_acc": round(acc, 4),
                 "by_length": len_stats, "error_samples": errors}
        if attrs is not None:
            entry["by_font"] = group_metrics(preds, targets, attrs, "font")
            entry["by_distort"] = group_metrics(preds, targets, attrs, "distort")
        results[name] = entry
        print(f"[{name}] n={len(preds)} CER={cer:.4f} 整句准确率={acc:.4f}")
        if attrs is not None:
            print("  by_font:", entry["by_font"])
            print("  by_distort:", entry["by_distort"])

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
