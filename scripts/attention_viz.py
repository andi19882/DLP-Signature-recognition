# -*- coding: utf-8 -*-
"""
注意力可视化
============
加载 CNN+Transformer 检查点，对样本图像自回归解码并记录每一步
"预测字符 -> 图像列"的交叉注意力（取最后一层、多头上平均），
绘制 图像 + 注意力热图叠加 的对比图。

用法：
  py scripts/attention_viz.py --ckpt models/e2_transformer/best.pt \
      --syn-test data/synthetic_test --n 12 --out outputs/figures/attention_viz.png
"""
import argparse
import json
import os

import numpy as np
import torch
from PIL import Image

import data_utils as du
import model as M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--syn-test", default="data/synthetic_test")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--out", default="outputs/figures/attention_viz.png")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device)
    c2i = ckpt["vocab"]
    i2c = {i: c for c, i in c2i.items()}
    V = len(c2i)
    model = M.CNNTransformer(V).to(device).eval()
    model.load_state_dict(ckpt["model"])

    recs = []
    with open(os.path.join(args.syn_test, "labels.jsonl"), "r", encoding="utf-8") as f:
        for ln in f:
            recs.append(json.loads(ln))
    rng = np.random.default_rng(args.seed)
    idx = rng.choice(len(recs), args.n, replace=False)

    fig, axes = plt.subplots(args.n, 1, figsize=(10, 2.2 * args.n))
    if args.n == 1:
        axes = [axes]
    for ax, i in zip(axes, idx):
        rec = recs[i]
        img = du.preprocess_image(Image.open(os.path.join(args.syn_test, "images", rec["image"])))
        w = img.shape[1]
        x = torch.from_numpy(du.normalize_image(img)).unsqueeze(0).unsqueeze(0).to(device)
        tokens, attn = model.greedy_decode(x, return_attn=True)
        # attn: (T, layers, B, heads, S) -> 取最后一层、多头平均、B=0
        last = attn[:, -1, 0].mean(dim=1).cpu().numpy()   # (T, S)
        pred_ids = tokens[0].tolist()
        text = "".join(i2c[t] for t in pred_ids
                       if t not in (du.PAD_ID, du.BOS_ID, du.EOS_ID))
        # 每一步（去掉 BOS）的注意力向量上采样到图像宽度
        steps = min(len(text), last.shape[0])
        heat = np.zeros((steps, w))
        S = last.shape[1]
        xs = np.linspace(0, w - 1, S)
        for s in range(steps):
            heat[s] = np.interp(np.arange(w), xs, last[s])
        # 图像显示
        ax.imshow(1 - img.astype(np.float32) / 255.0, cmap="gray_r", aspect="auto",
                  extent=[0, w, steps + 1.2, 0.6])
        # 每步一个色带
        cmap = plt.get_cmap("jet")
        for s in range(steps):
            alpha = 0.45
            colored = cmap(heat[s] / max(1e-6, heat[s].max()))
            rgba = np.zeros((1, w, 4))
            rgba[0, :, :] = colored[:, :4]
            rgba[0, :, 3] = alpha * heat[s] / max(1e-6, heat[s].max())
            ax.imshow(rgba, extent=[0, w, steps - s + 0.6, steps - s + 1.2],
                      aspect="auto", interpolation="bilinear")
            ax.text(w + 6, steps - s + 0.9, text[s] if s < len(text) else "?",
                    fontsize=13, va="center", fontproperties="SimHei")
        ax.set_ylim(0.4, steps + 1.4)
        ax.set_xlim(0, w + 70)
        ax.set_yticks([])
        ax.set_xticks([])
        ax.set_title(f"pred: {text}   target: {rec['text']}   font: {rec.get('font')}",
                     fontsize=11, fontproperties="SimHei")
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=130, bbox_inches="tight")
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
