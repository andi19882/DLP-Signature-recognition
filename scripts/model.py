# -*- coding: utf-8 -*-
"""
模型定义
========
1. CRNN（基线）      : CNN 特征提取 + BiLSTM + CTC 解码
2. CNN-Transformer（主模型）: ResNet18 特征提取 + Transformer Decoder 自回归解码

两者共享同一个 CNN 骨干（ResNet18，下采样到 H/8），便于公平对比解码策略：
CTC（非自回归、需序列对齐） vs Transformer（自回归、注意力对齐）。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# CNN 骨干：ResNet18 改造（输入 H=64 -> 特征图 H=8）
# ---------------------------------------------------------------------------
class ResNet18Encoder(nn.Module):
    """ResNet18，仅保留到 layer4，并将 layer3/4 的 stride 改为 1，
    最终下采样 8 倍：H/8 x W/8 x 512。"""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        def block(in_c, out_c, stride=1):
            return nn.Sequential(
                BasicBlock(in_c, out_c, stride),
                BasicBlock(out_c, out_c, 1),
            )

        self.layer1 = block(64, 64, 1)      # /4
        self.layer2 = block(64, 128, 2)     # /8
        self.layer3 = block(128, 256, 1)    # /8（改 stride）
        self.layer4 = block(256, 512, 1)    # /8（改 stride）
        self.out_channels = 512

    def forward(self, x):
        x = self.maxpool(F.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x  # (B, 512, H/8, W/8)


class BasicBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride, bias=False),
                nn.BatchNorm2d(out_c),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


# ---------------------------------------------------------------------------
# Transformer Decoder（自回归）
# ---------------------------------------------------------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=256, dropout=0.1):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(x + self.pe[:, : x.size(1)])


class TransformerDecoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_ff, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(dim_ff, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None, return_attn=False):
        t = self.norm1(tgt)
        t2, _ = self.self_attn(t, t, t, attn_mask=tgt_mask)
        tgt = tgt + self.dropout(t2)
        t = self.norm2(tgt)
        t2, attn_w = self.cross_attn(t, memory, memory, attn_mask=memory_mask,
                                     average_attn_weights=False)
        tgt = tgt + self.dropout(t2)
        t = self.norm3(tgt)
        tgt = tgt + self.dropout(self.ff(t))
        if return_attn:
            return tgt, attn_w
        return tgt


class TransformerDecoder(nn.Module):
    def __init__(self, d_model, nhead, num_layers, dim_ff, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList(
            [TransformerDecoderLayer(d_model, nhead, dim_ff, dropout) for _ in range(num_layers)]
        )

    def forward(self, tgt, memory, tgt_mask=None, return_attn=False):
        attns = []
        for layer in self.layers:
            if return_attn:
                tgt, aw = layer(tgt, memory, tgt_mask=tgt_mask, return_attn=True)
                attns.append(aw)
            else:
                tgt = layer(tgt, memory, tgt_mask=tgt_mask)
        if return_attn:
            return tgt, torch.stack(attns, dim=0)   # (layers, B, heads, T, S)
        return tgt


# ---------------------------------------------------------------------------
# 1) CRNN（基线）：ResNet18 + BiLSTM + CTC
# ---------------------------------------------------------------------------
class CRNN(nn.Module):
    def __init__(self, vocab_size, hidden=256, num_lstm=2, dropout=0.1):
        super().__init__()
        self.encoder = ResNet18Encoder()
        # 特征图 (B, 512, 8, W/8) -> 按列展平 (B, W/8, 512*8)
        self.proj = nn.Linear(512 * 8, hidden)
        self.rnn = nn.LSTM(hidden, hidden, num_lstm, bidirectional=True,
                           batch_first=True, dropout=dropout if num_lstm > 1 else 0)
        self.head = nn.Linear(hidden * 2, vocab_size + 1)  # +1 为 CTC blank
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        feat = self.encoder(x)                       # (B,512,8,W/8)
        B, C, H, W = feat.shape
        feat = feat.permute(0, 3, 1, 2).reshape(B, W, C * H)
        feat = self.dropout(self.proj(feat))
        feat, _ = self.rnn(feat)
        return self.head(feat)                       # (B, W, vocab)


# ---------------------------------------------------------------------------
# 2) CNN-Transformer（主模型）：ResNet18 + Transformer Decoder
# ---------------------------------------------------------------------------
class CNNTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=256, nhead=8, num_layers=4,
                 dim_ff=1024, dropout=0.1, max_len=64):
        super().__init__()
        self.encoder = ResNet18Encoder()
        self.proj = nn.Conv2d(512, d_model, 1)
        self.pos_enc = PositionalEncoding(d_model, max_len=512, dropout=dropout)
        self.decoder = TransformerDecoder(d_model, nhead, num_layers, dim_ff, dropout)
        self.embed = nn.Embedding(vocab_size, d_model)
        self.tgt_pe = PositionalEncoding(d_model, max_len=max_len + 4, dropout=dropout)
        self.head = nn.Linear(d_model, vocab_size)
        self.max_len = max_len

    def encode(self, x):
        feat = self.encoder(x)                       # (B,512,8,W/8)
        feat = self.proj(feat)                       # (B,d,8,W/8)
        feat = feat.mean(dim=2)                      # (B,d,W/8) 高度池化
        feat = feat.permute(0, 2, 1)                 # (B,W/8,d)
        feat = self.pos_enc(feat)                    # 位置编码
        return feat

    def forward(self, x, tgt, teacher_force=True):
        """tgt: (B, L) 含 BOS；返回 (B, L-1, vocab) 预测 tgt[1:] 的对数概率。"""
        memory = self.encode(x)
        tgt_in = self.embed(tgt[:, :-1])             # 输入不含最后一个 token
        tgt_in = self.tgt_pe(tgt_in)
        tgt_mask = causal_mask(tgt_in.size(1), tgt_in.device)
        out = self.decoder(tgt_in, memory, tgt_mask=tgt_mask)
        return self.head(out)

    @torch.no_grad()
    def greedy_decode(self, x, max_len=None, return_attn=False):
        """自回归贪心解码，返回 (B, L) token id 序列（含 EOS 截断）。
        return_attn=True 时额外返回每步交叉注意力 (layers, B, heads, T, S)。"""
        max_len = max_len or self.max_len
        memory = self.encode(x)
        B = x.size(0)
        tokens = torch.full((B, 1), 1, device=x.device, dtype=torch.long)  # BOS
        finished = torch.zeros(B, dtype=torch.bool, device=x.device)
        attn_all = []
        for _ in range(max_len):
            tgt_in = self.tgt_pe(self.embed(tokens))
            tgt_mask = causal_mask(tgt_in.size(1), x.device)
            if return_attn:
                out, aw = self.decoder(tgt_in, memory, tgt_mask=tgt_mask, return_attn=True)
                attn_all.append(aw[:, :, :, -1, :])   # 每层最后一步的注意力
            else:
                out = self.decoder(tgt_in, memory, tgt_mask=tgt_mask)
            logits = self.head(out[:, -1])           # (B, vocab)
            nxt = logits.argmax(-1)
            nxt[finished] = 0                        # PAD 占位
            tokens = torch.cat([tokens, nxt.unsqueeze(1)], dim=1)
            finished |= nxt == 2                     # EOS
            if finished.all():
                break
        if return_attn:
            attn_all = torch.stack(attn_all, dim=0)  # (T, layers, B, heads, S)
            return tokens, attn_all
        return tokens


    @torch.no_grad()
    def beam_decode(self, x, beam_size=5, max_len=None):
        """束搜索解码。返回 [(token_id 列表, 归一化对数概率, 是否完成), ...] 按分数降序。"""
        max_len = max_len or self.max_len
        memory = self.encode(x)
        if x.size(0) != 1:
            ids = self.greedy_decode(x, max_len)
            return [([t for t in ids[0].tolist()], 0.0, True)]
        beams = [([1], 0.0, False)]  # BOS
        for _ in range(max_len):
            new_beams = []
            for toks, score, done in beams:
                if done:
                    new_beams.append((toks, score, done))
                    continue
                tgt_in = self.tgt_pe(self.embed(torch.tensor([toks], device=x.device)))
                tgt_mask = causal_mask(len(toks), x.device)
                out = self.decoder(tgt_in, memory, tgt_mask=tgt_mask)
                logp = self.head(out[0, -1]).log_softmax(-1)
                topv, topi = logp.topk(beam_size)
                for v, i in zip(topv.tolist(), topi.tolist()):
                    new_beams.append((toks + [i], score + v, done or i == 2))
            new_beams.sort(key=lambda t: t[1] / len(t[0]), reverse=True)
            beams = new_beams[:beam_size]
            if all(b[2] for b in beams):
                break
        return beams


def causal_mask(length, device):
    """下三角因果 mask：(length, length)，True 表示需要屏蔽。"""
    return torch.triu(torch.ones(length, length, dtype=torch.bool, device=device), diagonal=1)
