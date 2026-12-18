# -*- coding: utf-8 -*-
"""
中文手写签名识别 Demo（Flask Web 应用）
======================================
功能：
  1. 网页手写板签名（canvas）→ 实时识别
  2. 上传签名照片 → 自动预处理（二值化、裁剪、缩放）→ 识别

预处理流程（与训练一致）：
  灰度 → Otsu 二值化 → 墨迹包围盒裁剪 → 留白 → 固定高度 64 缩放

运行：
  py web/app.py --ckpt models/e2_transformer/best.pt --port 5000
"""
import argparse
import base64
import io
import json
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageOps

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import data_utils as du
import model as M

from flask import Flask, jsonify, render_template, request

app = Flask(__name__)
MODEL = None
I2C = None


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    c2i = ckpt["vocab"]
    i2c = {i: c for c, i in c2i.items()}
    V = len(c2i)
    m = M.CNNTransformer(V).to(device).eval()
    m.load_state_dict(ckpt["model"])
    return m, i2c


def preprocess_photo_legacy(pil_img: Image.Image) -> np.ndarray:
    """照片预处理：灰度 → 自适应二值化 → 裁剪墨迹 → 缩放 H=64。"""
    import cv2
    gray = np.asarray(pil_img.convert("L"))
    gray = cv2.medianBlur(gray, 3)
    # 自适应阈值（对光照不均更鲁棒），失败则回退 Otsu
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY, 31, 15)
    ys, xs = np.where(bw < 128)
    if len(xs) == 0:
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        ys, xs = np.where(bw < 128)
    if len(xs) == 0:
        return du.preprocess_image(pil_img)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    pad = int(0.08 * max(x1 - x0, y1 - y0)) + 4
    H, W = bw.shape
    x0 = max(0, x0 - pad); x1 = min(W - 1, x1 + pad)
    y0 = max(0, y0 - pad); y1 = min(H - 1, y1 + pad)
    crop = Image.fromarray(bw[y0:y1 + 1, x0:x1 + 1])
    return du.preprocess_image(crop)


def preprocess_photo(pil_img):
    """定位单行深色签名。仅用连通域确定边界，框内保留原始笔画。"""
    import cv2
    im = ImageOps.exif_transpose(pil_img).convert("L")
    im.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
    gray = np.asarray(im)
    if gray.min() > 235 or int(gray.max()) - int(gray.min()) < 18:
        raise ValueError("未找到清晰笔迹，请拍近一些或加深笔迹。")
    blurred = cv2.medianBlur(gray, 3)
    mask = cv2.adaptiveThreshold(blurred,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV,31,15)
    stats = cv2.connectedComponentsWithStats(mask, connectivity=8)[2][1:]
    if not len(stats) or stats[:,4].sum() < 20:
        raise ValueError("未找到签名，请重拍。")
    # 排除孤立小点对外框的影响，保留靠近主体的偏旁与点画。
    core = stats[stats[:,4] >= max(4, stats[:,4].max() * .025)]
    # 远离字行的孤点即使颜色很深也不能决定裁剪范围。
    if len(core)>1:
        anchor = core[core[:,4].argmax()]
        radius = max(8, int(anchor[3]*.65))
        strong = core[core[:,4] >= max(4, anchor[4]*.08)]
        low = strong[:,:2].min(0)-radius
        high = (strong[:,:2]+strong[:,2:4]).max(0)+radius
        core = core[((core[:,:2]<high)&(core[:,:2]+core[:,2:4]>low)).all(1)]
    def bounds(s):
        return s[:,:2].min(0), (s[:,:2]+s[:,2:4]).max(0)
    if not len(core):
        raise ValueError("笔迹过小，请靠近签名拍摄。")
    lo, hi = bounds(core)
    margin = max(3, int((hi[1]-lo[1])*.18))
    near = ((stats[:,:2] < hi+margin) & (stats[:,:2]+stats[:,2:4] > lo-margin)).all(1)
    lo, hi = bounds(stats[near & (stats[:,4]>=3)])
    pad = max(1, round((hi[1]-lo[1])*.02))
    x,y = np.maximum(0,lo-pad)
    u,v = hi+pad
    # 亮白纸面保留灰度细节，阴影下用局部阈值去背景。
    crop = gray[y:v,x:u]
    paper = np.percentile(crop, 90, axis=1)
    if np.percentile(paper,10)<215 or np.percentile(crop,90)<225:
        crop = 255-mask[y:v,x:u]
    return du.preprocess_image(Image.fromarray(crop))


def preprocess_canvas(pil_img: Image.Image) -> np.ndarray:
    """手写板预处理：白底黑字已干净，重点是加粗鼠标细笔画 + 去锯齿。"""
    import cv2
    gray = np.asarray(pil_img.convert("L"))
    # 轻微模糊去锯齿 + 笔画膨胀加粗
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, bw = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)  # 墨=255
    bw = cv2.dilate(bw, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    ys, xs = np.where(bw > 0)
    if len(xs) == 0:
        return du.preprocess_image(pil_img)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    pad = int(0.08 * max(x1 - x0, y1 - y0)) + 4
    H, W = bw.shape
    x0 = max(0, x0 - pad); x1 = min(W - 1, x1 + pad)
    y0 = max(0, y0 - pad); y1 = min(H - 1, y1 + pad)
    crop = Image.fromarray(255 - bw[y0:y1 + 1, x0:x1 + 1])   # 转回白底黑字
    return du.preprocess_image(crop)


def predict_from_array(arr, topk=3):
    """arr: uint8 (H,W)。返回识别文本列表（Top-k）。"""
    global MODEL, I2C
    device = next(MODEL.parameters()).device
    x = torch.from_numpy(du.normalize_image(arr)).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        beams = MODEL.beam_decode(x, beam_size=5)
    texts = []
    for toks, score, _ in beams[:topk]:
        text = "".join(I2C[t] for t in toks
                       if t not in (du.PAD_ID, du.BOS_ID, du.EOS_ID))
        if text and text not in texts:
            texts.append(text)
    return texts or [""]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """接收 dataURL(png) 或上传文件 + mode(canvas/photo)，返回 Top-k 识别结果。"""
    global MODEL
    try:
        data = request.get_json(force=True)
        dataurl = data.get("image", "")
        mode = data.get("mode", "canvas")
        if "," in dataurl:
            dataurl = dataurl.split(",", 1)[1]
        raw = base64.b64decode(dataurl)
        img = Image.open(io.BytesIO(raw))
        if mode == "photo":
            arr = preprocess_photo(img)
        else:
            if img.convert("L").getextrema()[0] >= 200:
                raise ValueError("请先在手写板上签名。")
            arr = preprocess_canvas(img)
        preview = io.BytesIO()
        Image.fromarray(arr).save(preview, format="PNG")
        texts = predict_from_array(arr, topk=3)
        return jsonify({"ok": True, "text": texts[0] if texts else "", "candidates": texts,
                        "input_png": base64.b64encode(preview.getvalue()).decode(),
                        "width": int(arr.shape[1]), "height": int(arr.shape[0])})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)})


def main():
    global MODEL, I2C
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(app.root_path,"..","models","final.pt"))
    ap.add_argument("--port", type=int, default=5000)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    MODEL, I2C = load_model(args.ckpt, device)
    print(f"[demo] 模型加载完成（{args.ckpt}, device={device}）")
    app.run(host="127.0.0.1", port=args.port, debug=False)


if __name__ == "__main__":
    main()
