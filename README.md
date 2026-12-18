# 中文手写签名识别

[模型](scripts/model.py) · [训练](scripts/train.py) · [评测](scripts/chi_run.py) · [实验数据](metrics.json) · [网页代码](web/)

## [在线演示](https://dlp-signature-andi19882.spiffy-iris-1437.chatgpt.site)

可直接手写或选择照片，签名只在浏览器内处理。

<details>
<summary>本地运行</summary>

将训练得到的权重放在 `models/E7.pt`，在仓库根目录运行后打开 [签名识别页面](http://127.0.0.1:5000/)。

```bash
python -m pip install -r requirements.txt
python web/app.py --ckpt models/E7.pt
```

</details>

## 训练数据

- [ChiSig 真人签名](https://github.com/dskezju/ChiSig)　`ChiSig.tar.gz` 放在仓库根目录
- [CASIA 手写文本行](https://huggingface.co/datasets/Teklia/CASIA-HWDB2-line)　`train.parquet`、`validation.parquet`、`test.parquet` 放在 `data/hwdb/data/`
- [合成姓名](scripts/make_synthetic.py)　使用 Windows 字体生成

<details>
<summary>训练与评测命令（PowerShell）</summary>

```powershell
python scripts/make_synthetic.py --num 60000 --seed 42 --out data/synthetic --fonts STXINGKA,STKAITI,SIMKAI,STXINWEI,SIMFANG,SIMHEI
python scripts/prepare_splits.py
python scripts/chi_prepare.py . ChiSig.tar.gz
# E2 按 25 轮调度，第 7 轮保存后手动停止，再执行后续命令
python scripts/train.py --model transformer --epochs 25 --out models/e2
python scripts/train.py --model transformer --init-from models/e2/best.pt --photo-aug --epochs 15 --out models/e4b
Copy-Item models/e4b/best.pt models/final.pt
python scripts/evaluate.py --model transformer --ckpt models/final.pt --out outputs/e4b.json
python scripts/chi_run.py .
python scripts/chi_summary.py .
Copy-Item ChiSig_data/E7.pt models/E7.pt
```

</details>
