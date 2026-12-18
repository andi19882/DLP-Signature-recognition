# 中文手写签名识别

深度学习实践课程大作业。输入一张单行中文签名，输出姓名。网页支持上传照片和直接书写。

最初用字体合成姓名训练模型，2,000 张合成测试图中有 1,843 张读对了整名。换成真人签名后，模型经常漏掉连在一起的字。比如“熊谷玉”被读成“熊玉”，“汤建章”只读出了“汤建”。加入 ChiSig 手写样本微调后，这两张都识别正确。

## 真人签名实验

[ChiSig](https://github.com/dskezju/ChiSig) 的文件名中带有签名文字。将同一姓名的图片放在同一个集合，按姓名分成训练、验证和测试三组，分别有 350、50 和 100 个姓名。测试姓名也从合成训练和验证名单中排除了重合项。

| 实验 | 每轮微调数据 | 整名识对数 | 整名准确率 | 字符错误率 |
| --- | --- | ---: | ---: | ---: |
| E5 | 直接用 E4b 推理 | 431 / 2,056 | 20.96% | 41.21% |
| E6 | 7,170 张真人签名 | 585 / 2,056 | 28.45% | 32.90% |
| E7 | E6 的数据加 1,200 张合成签名和 1,200 行手写文本 | 598 / 2,056 | 29.09% | 32.19% |

E6、E7 分别从 E4b 开始训练 3 轮。两组都取验证集字符错误率最低的权重，在测试集上逐字贪心解码。E7 比 E5 多读对 167 张。还有 578 张图的姓名含词表外汉字，计算整名准确率时也计入分母。各轮验证结果和其他对照见 [metrics.json](metrics.json)。

## 运行网页

在仓库根目录执行下列命令。实验环境为 Windows、Python 3.13、PyTorch 2.11 和 RTX 4060 Laptop 8 GB。网页可用 CPU 推理，真人签名微调使用支持 BF16 的 CUDA 显卡。

```bash
python -m pip install -r requirements.txt
python web/app.py --ckpt models/E7.pt --port 5000
```

打开 http://127.0.0.1:5000 。上传浅色纸面上的单个姓名，核对页面显示的裁剪图和候选结果。网页使用束宽 5 的搜索。仓库只提供代码和汇总数据，运行前需要将 E7 权重放到上述路径，或按下文训练生成。

## 训练和评测

图像统一为 64 像素高。改过步长的 ResNet-18 沿宽度输出特征序列，四层 Transformer 解码器以已读出的字符为前缀预测下一字。对照模型使用双向 LSTM 和 CTC。网络定义见 [model.py](scripts/model.py)。

### 1. 准备数据

- 从 [CASIA-HWDB2-line](https://huggingface.co/datasets/Teklia/CASIA-HWDB2-line) 下载文本行，将 train.parquet、validation.parquet、test.parquet 放在 `data/hwdb/data/`。图像字段需要包含 bytes。
- 从 ChiSig 作者仓库下载 ChiSig.tar.gz，放在项目根目录。划分脚本核对压缩包摘要，解码并按像素去重。
- 合成脚本使用 Windows 字体，路径见 [make_synthetic.py](scripts/make_synthetic.py)。六种训练字体之外，测试时还用到幼圆和华文隶书。

```bash
python scripts/make_synthetic.py --num 60000 --seed 42 --out data/synthetic --fonts STXINGKA,STKAITI,SIMKAI,STXINWEI,SIMFANG,SIMHEI
python scripts/prepare_splits.py
python scripts/chi_prepare.py . ChiSig.tar.gz
```

### 2. 训练基础模型并加入照片增强

E2 的原训练计划为 25 轮，实际保留前 7 轮的最佳权重。学习率按总步数调度，复现实验时保留 25 轮的设置，在第 7 轮保存完成后停止。E4b 加入透视、光照、模糊和噪声变化。以下命令适用于 PowerShell。

```powershell
python scripts/train.py --model transformer --epochs 25 --out models/e2
python scripts/train.py --model transformer --init-from models/e2/best.pt --photo-aug --epochs 15 --out models/e4b
Copy-Item models/e4b/best.pt models/final.pt
python scripts/evaluate.py --model transformer --ckpt models/final.pt --out outputs/e4b.json
```

训练 CRNN 时使用 `--model crnn`。仅合成图训练的 E4a 使用 `--no-hwdb`，仍从 HWDB 训练标签构建共享词表。外部对照 E0 在单独环境安装 PaddlePaddle 和 PaddleX OCR 依赖后运行 [eval_paddle_e0.py](scripts/eval_paddle_e0.py)，使用 [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) 的 PP-OCRv5_server_rec 权重。

### 3. 微调与导出

```powershell
python scripts/chi_run.py .
python scripts/chi_summary.py .
Copy-Item ChiSig_data/E7.pt models/E7.pt
```

逐图预测保存在 `ChiSig_data/predictions.csv`。重复运行会更新同目录下的模型和评测文件。照片裁剪对照可用 `python web/check_photo.py .` 单独运行，使用 E4b 和合成验证集第 61–120 张图。

