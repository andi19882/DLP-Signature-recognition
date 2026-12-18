# -*- coding: utf-8 -*-
"""
训练脚本
========
支持两种模型：
  --model crnn         CNN + BiLSTM + CTC（基线）
  --model transformer  CNN + Transformer Decoder（主模型）

数据：合成签名 + CASIA-HWDB2 文本行 按原始样本数混合。

用法示例：
  py scripts/train.py --model transformer --syn-root data/synthetic --hwdb-parquet data/hwdb/data/train.parquet \
      --vocab data/vocab.json --out models/transformer --epochs 30
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import data_utils as du
import model as M


# ---------------------------------------------------------------------------
# 指标
# ---------------------------------------------------------------------------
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


def ctc_greedy_decode(log_probs, blank):
    """log_probs: (T, vocab+1) -> 去重复去 blank 的 id 列表。"""
    ids = log_probs.argmax(-1).tolist()
    out = []
    prev = blank
    for i in ids:
        if i != blank and i != prev:
            out.append(i)
        prev = i
    return out


def compute_metrics(preds, targets):
    """preds/targets: list[str]。返回 (CER, 整句准确率)。"""
    total_ed, total_len, exact_hits = 0, 0, 0
    for p, t in zip(preds, targets):
        total_ed += edit_distance(p, t)
        total_len += max(1, len(t))
        exact_hits += (p == t)
    return total_ed / total_len, exact_hits / len(targets)


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def feats_len(img_w):
    """ResNet18Encoder 输出宽度（8 倍下采样，stride 修正）。"""
    w1 = (img_w - 1) // 2 + 1
    w2 = (w1 - 1) // 2 + 1
    return max(1, (w2 - 1) // 2 + 1)


def ids_to_text(ids, i2c):
    return "".join(i2c[i] for i in ids if i not in (du.PAD_ID, du.BOS_ID, du.EOS_ID, du.UNK_ID))


def maybe_load_pretrained(model, encoder_name="encoder"):
    """尝试加载 torchvision ResNet18 权重（RGB->灰度均值转换）。"""
    try:
        from torchvision.models import resnet18, ResNet18_Weights
        enc = getattr(model, encoder_name)
        ref = resnet18(weights=ResNet18_Weights.DEFAULT)
        sd = ref.state_dict()
        sd["conv1.weight"] = sd["conv1.weight"].mean(dim=1, keepdim=True)  # RGB -> gray
        enc_state = {k.replace("encoder.", ""): v for k, v in enc.state_dict().items()}
        missing, unexpected = enc.load_state_dict(sd, strict=False)
        print(f"[pretrain] ImageNet ResNet18 权重加载完成，未匹配: {len(unexpected)} 键（正常）")
    except Exception as e:
        print(f"[pretrain] 加载失败（继续从头训练）: {e}")


# ---------------------------------------------------------------------------
# 训练循环
# ---------------------------------------------------------------------------
def train_epoch(model, loader, opt, scaler, device, args, vocab_size, i2c, sched=None):
    model.train()
    total_loss, total_n, t0 = 0.0, 0, time.time()
    for step, (imgs, labs, texts) in enumerate(loader):
        imgs, labs = imgs.to(device, non_blocking=True), labs.to(device, non_blocking=True)
        if args.model == "transformer":
            # teacher forcing：预测 labs[:,1:]，输入 labs[:,:-1]
            logits = model(imgs, labs)                     # (B, L-1, V)
            loss = F.cross_entropy(logits.reshape(-1, vocab_size), labs[:, 1:].reshape(-1),
                                   ignore_index=du.PAD_ID, label_smoothing=0.1)
        else:
            logits = model(imgs)                           # (B, T, V+1) blank=V
            log_probs = logits.log_softmax(-1).permute(1, 0, 2)   # (T, B, V+1)
            in_lens = torch.tensor([feats_len(imgs[i].shape[-1]) for i in range(imgs.size(0))],
                                   dtype=torch.long, device=device)
            # CTC 标签：去掉 BOS/EOS
            ctc_labs = labs[:, 1:-1].clone()
            ctc_labs[ctc_labs == du.EOS_ID] = du.PAD_ID
            tgt_lens = (ctc_labs != du.PAD_ID).sum(1)
            loss = F.ctc_loss(log_probs, ctc_labs, in_lens, tgt_lens, blank=vocab_size,
                              reduction="mean", zero_infinity=True)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(opt)
        scaler.update()
        if sched is not None:
            sched.step()          # 按 step 更新学习率（warmup + cosine）
        total_loss += loss.item()
        total_n += 1
        if step % 1000 == 999:
            torch.cuda.empty_cache()   # 周期性释放碎片，降低偶发 CUDA 崩溃概率
        if step % 50 == 0:
            print(f"  step {step}/{len(loader)} loss={loss.item():.4f} "
                  f"lr={opt.param_groups[0]['lr']:.2e} ({time.time()-t0:.0f}s)", flush=True)
    return total_loss / max(1, total_n), total_n


@torch.no_grad()
def evaluate(model, loader, device, args, vocab_size, i2c, limit=None):
    model.eval()
    preds, targets = [], []
    for k, (imgs, labs, texts) in enumerate(loader):
        imgs = imgs.to(device, non_blocking=True)
        if args.model == "transformer":
            ids = model.greedy_decode(imgs)
            for row in ids:
                preds.append(ids_to_text(row.tolist(), i2c))
        else:
            logits = model(imgs)                          # (B,T,V+1)
            lp = logits.log_softmax(-1)
            for b in range(imgs.size(0)):
                seq = ctc_greedy_decode(lp[b], blank=vocab_size)
                preds.append(ids_to_text(seq, i2c))
        targets.extend(texts)
        if limit and (k + 1) * args.batch_size >= limit:
            break
    return compute_metrics(preds, targets), preds, targets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["crnn", "transformer"], required=True)
    ap.add_argument("--size", choices=["base", "large"], default="base",
                    help="transformer 容量：base(17M) / large(d=384,6层,~25M)")
    ap.add_argument("--syn-root", type=str, default="data/synthetic")
    ap.add_argument("--syn-root2", type=str, default=None,
                    help="额外合成数据源（如强扰动档），与主合成集拼接")
    ap.add_argument("--val-root", type=str, default="data/synthetic_val")
    ap.add_argument("--hwdb-parquet", type=str, default="data/hwdb/data/train.parquet")
    ap.add_argument("--vocab", type=str, default="data/vocab.json")
    ap.add_argument("--out", type=str, default="models/run")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup-steps", type=int, default=1500)
    ap.add_argument("--pretrained", action="store_true", help="加载 ImageNet 预训练 CNN 权重")
    ap.add_argument("--resume", action="store_true", help="从 out/last.pt 断点续训")
    ap.add_argument("--no-hwdb", action="store_true", help="仅用合成签名数据（混合训练消融）")
    ap.add_argument("--photo-aug", action="store_true", help="对合成样本做照片化增强（相机拍摄模拟）")
    ap.add_argument("--init-from", type=str, default=None,
                    help="从指定检查点加载模型权重后微调（不恢复优化器/调度）")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    # Windows + cu128 下 cuDNN 卷积内核会偶发 CUDNN_STATUS_EXECUTION_FAILED，
    # 禁用 cuDNN 回退原生 CUDA 卷积（略慢但稳定）
    torch.backends.cudnn.enabled = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")

    # 词表：HWDB 全量字符 + 合成姓名字符
    syn_texts = []
    with open(os.path.join(args.syn_root, "labels.jsonl"), "r", encoding="utf-8") as f:
        for line in f:
            syn_texts.append(json.loads(line)["text"])
    import pandas as pd
    hwdb_texts = pd.read_parquet(args.hwdb_parquet)["text"].astype(str).tolist()
    c2i, _ = du.build_vocab(hwdb_texts + syn_texts)
    du.save_vocab(c2i, args.vocab)
    i2c = {i: c for c, i in c2i.items()}
    vocab_size = len(c2i)
    print(f"vocab_size={vocab_size}")

    # 数据
    syn_ds = du.SignatureDataset(args.syn_root, c2i, photo_aug=args.photo_aug)
    print("计算图像宽度索引...")
    syn_widths = syn_ds.widths()
    if args.syn_root2:
        syn_ds2 = du.SignatureDataset(args.syn_root2, c2i, photo_aug=args.photo_aug)
        syn_widths = syn_widths + syn_ds2.widths()
        syn_ds = torch.utils.data.ConcatDataset([syn_ds, syn_ds2])
        print(f"额外合成数据源: {args.syn_root2}")
    if args.no_hwdb:
        # 仅合成数据（混合训练消融）
        mix_ds = syn_ds
        sampler = du.WidthSortedBatchSampler(len(syn_ds), args.batch_size, seed=args.seed)
    else:
        hwdb_ds = du.HWDBDataset(args.hwdb_parquet, c2i)
        hwdb_widths = hwdb_ds.widths()
        mix_ds = du.WidthBalancedDataset(syn_ds, hwdb_ds, syn_widths, hwdb_widths, seed=args.seed)
        sampler = du.WidthSortedBatchSampler(len(mix_ds), args.batch_size, seed=args.seed)
    # 注：pin_memory=False —— Windows 下 pin_memory+多进程 worker 组合会导致偶发
    # CUDA 底层崩溃（AbortHandler），实测关闭后稳定
    loader = DataLoader(mix_ds, batch_sampler=sampler, num_workers=2, pin_memory=False,
                        collate_fn=du.collate_ocr, persistent_workers=True)
    # 验证集：独立 seed 生成的合成签名
    val_ds = du.SignatureDataset(args.val_root, c2i)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=2, pin_memory=False, collate_fn=du.collate_ocr)

    # 模型
    if args.model == "transformer":
        if args.size == "large":
            model = M.CNNTransformer(vocab_size, d_model=384, nhead=8, num_layers=6, dim_ff=1536)
        else:
            model = M.CNNTransformer(vocab_size)
    else:
        model = M.CRNN(vocab_size)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model={args.model} params={n_params/1e6:.2f}M")

    if args.pretrained and not args.resume:
        maybe_load_pretrained(model)

    if args.init_from:
        init_ckpt = torch.load(args.init_from, map_location=device)
        model.load_state_dict(init_ckpt["model"])
        print(f"[init-from] 已加载 {args.init_from} 的模型权重（从头优化）")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = args.epochs * len(loader)
    step_offset = 0
    def lr_lambda(step):
        s = step + step_offset
        if s < args.warmup_steps:
            return (s + 1) / max(1, args.warmup_steps)
        prog = (s - args.warmup_steps) / max(1, total_steps - args.warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda, last_epoch=-1)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    os.makedirs(args.out, exist_ok=True)
    history = []
    best_cer = 1e9
    start_epoch = 1
    if args.resume and os.path.exists(os.path.join(args.out, "last.pt")):
        ckpt = torch.load(os.path.join(args.out, "last.pt"), map_location=device)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        step_offset = ckpt.get("step", (ckpt["epoch"] - 1) * len(loader))
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        hp = os.path.join(args.out, "history.json")
        if os.path.exists(hp):
            history = json.load(open(hp, encoding="utf-8"))
            if history:
                best_cer = min(h["val_cer"] for h in history)
        print(f"[resume] 从 epoch {start_epoch}（已训练 {step_offset} 步）继续，历史最优 val_cer={best_cer:.4f}")
    for epoch in range(start_epoch, args.epochs + 1):
        print(f"===== epoch {epoch}/{args.epochs} =====")
        sampler.set_epoch(epoch)
        loss, steps_done = train_epoch(model, loader, opt, scaler, device, args, vocab_size, i2c, sched)
        step_offset += steps_done
        (cer, acc), _, _ = evaluate(model, val_loader, device, args, vocab_size, i2c)
        print(f"epoch {epoch}: train_loss={loss:.4f} val_cer={cer:.4f} val_acc={acc:.4f}")
        history.append({"epoch": epoch, "train_loss": loss, "val_cer": cer, "val_acc": acc})
        with open(os.path.join(args.out, "history.json"), "w") as f:
            json.dump(history, f)
        torch.save({"epoch": epoch, "step": step_offset, "model": model.state_dict(),
                    "opt": opt.state_dict(), "scaler": scaler.state_dict(), "vocab": c2i},
                   os.path.join(args.out, "last.pt"))
        if cer < best_cer:
            best_cer = cer
            torch.save({"epoch": epoch, "step": step_offset, "model": model.state_dict(),
                        "vocab": c2i}, os.path.join(args.out, "best.pt"))
            print(f"  * new best val_cer={cer:.4f}")


if __name__ == "__main__":
    main()
