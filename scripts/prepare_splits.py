# -*- coding: utf-8 -*-
"""
分割准备脚本
============
在训练集生成完成后运行：
  1. 提取训练集姓名名单；
  2. 生成验证集（排除训练集姓名，仅训练字体）；
  3. 生成测试集（排除训练+验证姓名，全部 8 种字体含 2 种留出字体）；
  4. 生成强扰动测试子集（distort=2）。

保证：三个集合姓名零重叠；测试集包含训练未见的字体/扰动配置。
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.path.join(HERE, "make_synthetic.py")
TRAIN_FONTS = "STXINGKA,STKAITI,SIMKAI,STXINWEI,SIMFANG,SIMHEI"   # 6 种训练字体
ALL_FONTS = TRAIN_FONTS + ",SIMYOU,STLITI"                        # 留出：幼圆、隶书


def run(cmd):
    print(">>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def read_names(root):
    path = os.path.join(root, "labels.jsonl")
    with open(path, "r", encoding="utf-8") as f:
        return {json.loads(ln)["text"] for ln in f}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(HERE, "..", "data"))
    ap.add_argument("--n-val", type=int, default=2000)
    ap.add_argument("--n-test", type=int, default=2000)
    ap.add_argument("--n-test-hard", type=int, default=1000)
    args = ap.parse_args()
    data = os.path.abspath(args.data_dir)
    py = sys.executable

    train_root = os.path.join(data, "synthetic")
    val_root = os.path.join(data, "synthetic_val")
    test_root = os.path.join(data, "synthetic_test")
    test_hard_root = os.path.join(data, "synthetic_test_hard")
    names_dir = os.path.join(data, "name_lists")
    os.makedirs(names_dir, exist_ok=True)

    # 1) 提取训练集姓名
    train_names = read_names(train_root)
    train_path = os.path.join(names_dir, "names_train.txt")
    with open(train_path, "w", encoding="utf-8") as f:
        f.write("\n".join(sorted(train_names)))
    print(f"训练集姓名数: {len(train_names)}")

    # 2) 验证集：排除训练集姓名
    run([py, GEN, "--num", str(args.n_val), "--out", val_root, "--seed", "100",
         "--fonts", TRAIN_FONTS, "--exclude-names", train_path])
    val_names = read_names(val_root)
    assert not (val_names & train_names), "验证集与训练集姓名重叠！"
    print(f"验证集姓名数: {len(val_names)}（与训练集无重叠 [OK]）")

    # 3) 测试集：排除训练+验证姓名，全部字体（含留出）
    val_path = os.path.join(names_dir, "names_val.txt")
    with open(val_path, "w", encoding="utf-8") as f:
        f.write("\n".join(sorted(val_names)))
    excl_path = os.path.join(names_dir, "names_train_val.txt")
    with open(excl_path, "w", encoding="utf-8") as f:
        f.write("\n".join(sorted(train_names | val_names)))
    run([py, GEN, "--num", str(args.n_test), "--out", test_root, "--seed", "200",
         "--fonts", ALL_FONTS, "--exclude-names", excl_path])
    test_names = read_names(test_root)
    assert not (test_names & train_names) and not (test_names & val_names), \
        "测试集与训练/验证集姓名重叠！"
    print(f"测试集姓名数: {len(test_names)}（与训练/验证无重叠 [OK]）")

    # 4) 强扰动测试子集：同样排除，distort=2
    run([py, GEN, "--num", str(args.n_test_hard), "--out", test_hard_root, "--seed", "300",
         "--fonts", ALL_FONTS, "--distort", "2", "--exclude-names", excl_path])
    hard_names = read_names(test_hard_root)
    assert not (hard_names & train_names) and not (hard_names & val_names), \
        "强扰动测试集与训练/验证集姓名重叠！"
    print(f"强扰动测试子集姓名数: {len(hard_names)}（无重叠 [OK]）")

    # 5) 冻结清单
    manifest = {
        "train": {"root": train_root, "n": len(read_names(train_root)),
                  "fonts": TRAIN_FONTS.split(","), "seed": 42, "num": 60000},
        "val": {"root": val_root, "n": len(val_names),
                "fonts": TRAIN_FONTS.split(","), "seed": 100, "num": args.n_val},
        "test": {"root": test_root, "n": len(test_names),
                 "fonts": ALL_FONTS.split(","), "seed": 200, "num": args.n_test},
        "test_hard": {"root": test_hard_root, "n": len(hard_names),
                      "fonts": ALL_FONTS.split(","), "seed": 300, "num": args.n_test_hard,
                      "distort": 2},
        "held_out_fonts": ["SIMYOU", "STLITI"],
        "name_disjoint": True,
    }
    with open(os.path.join(data, "split_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print("完成，split_manifest.json 已冻结。")


if __name__ == "__main__":
    main()

