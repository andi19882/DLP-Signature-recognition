# -*- coding: utf-8 -*-
"""
数据管线：词表构建、数据集、批处理
================================
数据来源：
  1. 合成签名数据集（make_synthetic.py 生成）: 签名图像 -> 姓名
  2. CASIA-HWDB2-line（真实手写文本行, parquet）: 文本行图像 -> 文本

图像预处理：灰度、缩放到固定高度 H=64（保持宽高比）、按 batch 最长宽度填充。
"""
import json
import os
from collections import Counter

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

# 特殊 token
PAD_ID, BOS_ID, EOS_ID, UNK_ID = 0, 1, 2, 3
PAD, BOS, EOS, UNK = "<PAD>", "<BOS>", "<EOS>", "<UNK>"

IMG_H = 64
MAX_W = 1024         # 超出则等比缩放（仅影响极长行）
MAX_TEXT_LEN = 64    # decoder 最大输出长度


# ---------------------------------------------------------------------------
# 词表
# ---------------------------------------------------------------------------
def build_vocab(texts, extra_chars=()):
    """从文本集合构建字符词表，返回 char->id, id->char。"""
    counter = Counter()
    for t in texts:
        counter.update(t)
    for ch in extra_chars:
        counter.update([ch])
    chars = [PAD, BOS, EOS, UNK] + [c for c, _ in counter.most_common()]
    c2i = {c: i for i, c in enumerate(chars)}
    return c2i, chars


def save_vocab(c2i, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"c2i": c2i}, f, ensure_ascii=False)


def load_vocab(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)["c2i"]


def encode_text(text, c2i):
    return [c2i.get(c, UNK_ID) for c in text]


# ---------------------------------------------------------------------------
# 图像预处理
# ---------------------------------------------------------------------------
def preprocess_image(pil_img: Image.Image) -> np.ndarray:
    """灰度化 + 固定高度缩放 + 转 float [-1, 1] 或 [0,1] 张量（此处返回 uint8 数组，归一化在 batch 层做）。"""
    if pil_img.mode != "L":
        pil_img = pil_img.convert("L")
    w, h = pil_img.size
    new_w = max(1, int(w * IMG_H / h))
    pil_img = pil_img.resize((new_w, IMG_H), Image.LANCZOS)
    if new_w > MAX_W:  # 极少发生，安全兜底
        pil_img = pil_img.resize((MAX_W, IMG_H), Image.LANCZOS)
    return np.asarray(pil_img, dtype=np.uint8)


def normalize_image(arr: np.ndarray) -> np.ndarray:
    """uint8 [0,255] -> float [0,1]。"""
    return arr.astype(np.float32) / 255.0


# ---------------------------------------------------------------------------
# 数据集
# ---------------------------------------------------------------------------
class SignatureDataset(Dataset):
    """合成签名数据集。labels.jsonl: {"image": fn, "text": name}"""

    def __init__(self, root, c2i, cache=True, photo_aug=False):
        self.c2i = c2i
        self.photo_aug = photo_aug
        self.rng = np.random.default_rng(2026)
        self.records = []
        with open(os.path.join(root, "labels.jsonl"), "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                # 绝对路径，避免多进程 worker 相对路径/盘符切换问题
                rec["image"] = os.path.abspath(os.path.join(root, "images", rec["image"]))
                self.records.append(rec)
        self.img_cache = {}

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        img = self.img_cache.get(idx)
        if img is None:
            img = preprocess_image(Image.open(rec["image"]))
            self.img_cache[idx] = img
        if self.photo_aug and self.rng.random() < 0.6:
            img = photo_augment(img, self.rng)
        label = encode_text(rec["text"], self.c2i)
        return normalize_image(img), label, rec["text"]

    def widths(self):
        """图像在 IMG_H 高度下的宽度列表（只读文件头）。"""
        ws = []
        for rec in self.records:
            ws.append(read_image_width(rec["image"]))
        return ws

    def attrs(self):
        """返回与 records 对齐的 {font, distort} 元信息列表（用于分组评测）。"""
        return [{"font": r.get("font", "?"), "distort": r.get("distort", 1)}
                for r in self.records]


class HWDBDataset(Dataset):
    """CASIA-HWDB2-line 文本行数据集（parquet: image, text）。"""

    def __init__(self, parquet_path, c2i, max_len=MAX_TEXT_LEN):
        import pandas as pd
        self.df = pd.read_parquet(parquet_path)
        self.c2i = c2i
        self.max_len = max_len
        # 只保留 JPEG bytes，避免反复持有 PIL 对象
        self.img_bytes = [r["bytes"] for r in self.df["image"]]
        self.texts = self.df["text"].astype(str).tolist()

    def __len__(self):
        return len(self.img_bytes)

    def __getitem__(self, idx):
        img = Image.open(__import__("io").BytesIO(self.img_bytes[idx]))
        text = str(self.texts[idx]).strip()
        if len(text) > self.max_len:
            text = text[: self.max_len]
        label = encode_text(text, self.c2i)
        return normalize_image(preprocess_image(img)), label, text

    def widths(self):
        """JPEG 头读取宽度，换算到 IMG_H 高度（HWDB 原高 128）。"""
        ws = []
        for b in self.img_bytes:
            with Image.open(__import__("io").BytesIO(b)) as im:
                ws.append(max(1, int(im.size[0] * IMG_H / im.size[1])))
        return ws


class MixedDataset(Dataset):
    """按概率混合两个数据集采样。"""

    def __init__(self, ds_a, ds_b, prob_a=0.5, seed=0):
        self.ds_a, self.ds_b, self.p = ds_a, ds_b, prob_a
        self.g = np.random.default_rng(seed)

    def __len__(self):
        return max(len(self.ds_a), len(self.ds_b)) * 2

    def __getitem__(self, idx):
        if self.g.random() < self.p:
            return self.ds_a[idx % len(self.ds_a)]
        return self.ds_b[idx % len(self.ds_b)]


class WidthBalancedDataset(Dataset):
    """拼接两个数据集，并按图像宽度排序，供 WidthSortedBatchSampler
    生成宽度接近的批次（大幅减少 padding 浪费）。

    items: 按宽度升序的 [(src, idx)]，src=0 表示 ds_a。
    """

    def __init__(self, ds_a, ds_b, width_a, width_b, chunk=1024, seed=0):
        self.ds_a, self.ds_b = ds_a, ds_b
        items = [(w, 0, i) for i, w in enumerate(width_a)]
        items += [(w, 1, i) for i, w in enumerate(width_b)]
        items.sort(key=lambda t: t[0])
        # 洗块，保证相邻宽度段混合、整体仍随机
        g = np.random.default_rng(seed)
        chunks = [items[i:i + chunk] for i in range(0, len(items), chunk)]
        g.shuffle(chunks)
        self.items = [t for c in chunks for t in c]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        _, src, i = self.items[idx]
        return self.ds_a[i] if src == 0 else self.ds_b[i]


class WidthSortedBatchSampler(torch.utils.data.Sampler):
    """在已按宽度排序的 WidthBalancedDataset 上，按相邻分组产出批次，
    每 epoch 重新洗块一次。"""

    def __init__(self, n_items, batch_size, chunk=1024, seed=0):
        self.n = n_items
        self.batch_size = batch_size
        self.chunk = chunk
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        g = np.random.default_rng(self.seed + self.epoch)
        n_chunk = self.chunk
        # 把排序好的索引分成块，洗块后按块内顺序取 batch
        idx = np.arange(self.n)
        chunks = [idx[i:i + n_chunk] for i in range(0, self.n, n_chunk)]
        g.shuffle(chunks)
        order = np.concatenate(chunks)
        batches = [order[i:i + self.batch_size] for i in range(0, self.n, self.batch_size)]
        g.shuffle(batches)
        for b in batches:
            yield b.tolist()

    def __len__(self):
        return (self.n + self.batch_size - 1) // self.batch_size

    def set_epoch(self, epoch):
        self.epoch = epoch


def read_image_width(path):
    """仅读文件头获取图像宽度（不解码像素）。"""
    with Image.open(path) as im:
        return im.size[0]


def scaled_width(w, src_h):
    """把原始宽度换算到 IMG_H 高度下的宽度。"""
    return max(1, int(w * IMG_H / src_h))


# ---------------------------------------------------------------------------
# 照片化增强：模拟手机拍摄纸质签名（透视、光照不均、模糊、轻微旋转）
# ---------------------------------------------------------------------------
def photo_augment(arr: np.ndarray, rng=None) -> np.ndarray:
    """arr: uint8 (H, W) 灰度图。返回增强后的 uint8 图。"""
    import cv2
    if rng is None:
        rng = np.random.default_rng()
    h, w = arr.shape
    img = arr

    # 1) 轻微透视变换（随手拍角度）
    if rng.random() < 0.7:
        m = 0.08
        src = np.float32([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]])
        dst = np.float32([
            [rng.uniform(-m, m) * w, rng.uniform(-m, m) * h],
            [w - 1 + rng.uniform(-m, m) * w, rng.uniform(-m, m) * h],
            [rng.uniform(-m, m) * w, h - 1 + rng.uniform(-m, m) * h],
            [w - 1 + rng.uniform(-m, m) * w, h - 1 + rng.uniform(-m, m) * h]])
        M = cv2.getPerspectiveTransform(src, dst)
        img = cv2.warpPerspective(img, M, (w, h), borderValue=255)

    # 2) 全局亮度/对比度
    alpha = float(rng.uniform(0.65, 1.35))
    beta = float(rng.uniform(-35, 35))
    img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255)

    # 3) 光照不均（阴影渐变/光斑）
    if rng.random() < 0.6:
        gx = np.linspace(rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), w)
        gy = np.linspace(rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), h)
        g = gx[None, :] + gy[:, None]
        img = np.clip(img + g * rng.uniform(15, 60), 0, 255)

    # 4) 轻微失焦模糊
    if rng.random() < 0.5:
        k = rng.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)

    # 5) 传感器噪声
    noise = rng.normal(0, rng.uniform(2, 10), img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 批处理
# ---------------------------------------------------------------------------
def collate_ocr(batch, pad_id=PAD_ID, bos_id=BOS_ID, eos_id=EOS_ID):
    """batch: [(img (1,H,W) float, label list[int], text str), ...]
    返回 img (B,1,H,Wmax) float、label (B,L+2)（BOS..EOS）、text 列表。
    注意：填充用 1.0（白底），归一化后 0 是墨迹。"""
    imgs, labels, texts = zip(*batch)
    max_w = max(a.shape[1] for a in imgs)
    B, H = len(imgs), IMG_H
    img_t = torch.ones(B, 1, H, max_w, dtype=torch.float32)   # 白底填充
    for i, a in enumerate(imgs):
        img_t[i, 0, :, : a.shape[1]] = torch.from_numpy(a)
    max_l = max(len(l) for l in labels)
    lab_t = torch.full((B, max_l + 2), pad_id, dtype=torch.long)
    for i, l in enumerate(labels):
        lab_t[i, 0] = bos_id
        lab_t[i, 1 : 1 + len(l)] = torch.tensor(l, dtype=torch.long)
        lab_t[i, 1 + len(l)] = eos_id
    return img_t, lab_t, list(texts)
