"""使用 PaddleX 的 PP-OCRv5_server_rec 评测已裁剪的文本行。"""
import argparse
import io
import json
import os

import numpy as np
from PIL import Image

from paddlex.inference import create_predictor


def edit_distance(a, b):
    la, lb = len(a), len(b)
    dp = np.zeros((la + 1, lb + 1), dtype=np.int64)
    dp[:, 0] = np.arange(la + 1)
    dp[0, :] = np.arange(lb + 1)
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1,
                           dp[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    return int(dp[la, lb])


def metrics(preds, targets):
    total_ed, total_len, hit = 0, 0, 0
    for p, t in zip(preds, targets):
        total_ed += edit_distance(p, t)
        total_len += max(1, len(t))
        hit += (p == t)
    return total_ed / total_len, hit / len(targets)


def predict_batch(predictor, arrays, batch_size=32):
    """按批喂入 numpy 数组列表，按输入顺序返回 rec_text 列表。"""
    texts = [None] * len(arrays)
    n_done = 0
    for start in range(0, len(arrays), batch_size):
        chunk = arrays[start:start + batch_size]
        for item in predictor.predict(chunk):
            texts[n_done] = item["rec_text"]
            n_done += 1
    # predict 生成器按序产出，防御性校验
    assert n_done == len(arrays), f"预测输出数 {n_done} != 输入数 {len(arrays)}"
    return texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--syn-test", default="data/synthetic_test")
    ap.add_argument("--syn-test-hard", default="data/synthetic_test_hard")
    ap.add_argument("--hwdb-test", default="data/hwdb/data/test.parquet")
    ap.add_argument("--rec-model", default="PP-OCRv5_server_rec",
                    help="PaddleOCR 预训练识别模型名（SVTR 系列）")
    ap.add_argument("--out", default="outputs/e0_paddle_results.json")
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    predictor = create_predictor(model_name=args.rec_model, device="gpu:0",
                                 batch_size=args.batch_size)
    print(f"[E0] 模型: {args.rec_model} (预训练, 仅推理)", flush=True)

    results = {}

    # ---- 合成签名测试集 ----
    records = []
    with open(os.path.join(args.syn_test, "labels.jsonl"), "r", encoding="utf-8") as f:
        for ln in f:
            rec = json.loads(ln)
            rec["path"] = os.path.join(args.syn_test, "images", rec["image"])
            records.append(rec)
    if args.max_samples:
        records = records[: args.max_samples]

    arrays = [np.array(Image.open(r["path"]).convert("RGB")) for r in records]
    targets = [r["text"] for r in records]
    fonts = [r.get("font", "?") for r in records]
    preds = predict_batch(predictor, arrays, args.batch_size)

    cer, acc = metrics(preds, targets)
    by_font = {}
    for p, t, f in zip(preds, targets, fonts):
        g = by_font.setdefault(f, {"n": 0, "ed": 0, "len": 0, "hit": 0})
        g["n"] += 1
        g["ed"] += edit_distance(p, t)
        g["len"] += max(1, len(t))
        g["hit"] += (p == t)
    by_font = {k: {"n": v["n"], "cer": round(v["ed"] / v["len"], 4),
                   "exact_acc": round(v["hit"] / v["n"], 4)}
               for k, v in sorted(by_font.items())}
    results["synthetic_test"] = {"n": len(preds), "cer": round(cer, 4),
                                 "exact_acc": round(acc, 4), "by_font": by_font}
    print(f"[synthetic_test] CER={cer:.4f} exact={acc:.4f}", flush=True)
    print(f"  by_font: {by_font}", flush=True)

    # ---- HWDB 测试集（流式分批，避免 OOM）----
    import pandas as pd
    df = pd.read_parquet(args.hwdb_test)
    texts_all = df["text"].astype(str).tolist()
    img_bytes_all = [r["bytes"] for r in df["image"]]
    if args.max_samples:
        texts_all, img_bytes_all = texts_all[: args.max_samples], img_bytes_all[: args.max_samples]

    preds = []
    bs = args.batch_size
    for start in range(0, len(texts_all), bs):
        chunk = []
        for b in img_bytes_all[start:start + bs]:
            chunk.append(np.array(Image.open(io.BytesIO(b)).convert("RGB")))
        n_done = 0
        for item in predictor.predict(chunk):
            preds.append(item["rec_text"])
            n_done += 1
        assert n_done == len(chunk)
        if (start + bs) % 1000 < bs:
            print(f"  hwdb {start+bs}/{len(texts_all)}", flush=True)

    cer, acc = metrics(preds, texts_all)
    results["hwdb_test"] = {"n": len(preds), "cer": round(cer, 4),
                            "exact_acc": round(acc, 4)}
    print(f"[hwdb_test] CER={cer:.4f} exact={acc:.4f}", flush=True)

    # ---- 强扰动合成子集（可选）----
    if args.syn_test_hard and os.path.exists(args.syn_test_hard):
        recs_h = []
        with open(os.path.join(args.syn_test_hard, "labels.jsonl"), "r", encoding="utf-8") as f:
            for ln in f:
                r = json.loads(ln)
                r["path"] = os.path.join(args.syn_test_hard, "images", r["image"])
                recs_h.append(r)
        arrays = [np.array(Image.open(r["path"]).convert("RGB")) for r in recs_h]
        preds_h = predict_batch(predictor, arrays, args.batch_size)
        cer, acc = metrics(preds_h, [r["text"] for r in recs_h])
        results["synthetic_test_hard"] = {"n": len(preds_h), "cer": round(cer, 4),
                                          "exact_acc": round(acc, 4)}
        print(f"[synthetic_test_hard] CER={cer:.4f} exact={acc:.4f}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    results["model"] = f"{args.rec_model} (pretrained, external reference)"
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
