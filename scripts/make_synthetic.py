# -*- coding: utf-8 -*-
"""
合成中文签名数据集生成器
========================
用本机中文字体（华文行楷/楷体/隶书等）+ 手写模拟变换，生成
"签名图像 -> 姓名文本" 训练对。

模拟手写签名的主要手法：
  1. 逐字渲染 + 字符级随机位移/旋转（签名常见连笔、重叠）
  2. 全局倾斜（slant）、弹性形变（模拟笔画肌肉抖动）
  3. 笔画粗细变化（膨胀/腐蚀）、墨迹晕染（模糊+阈值）
  4. 随机噪声、斑点、背景纹理
  5. 统一缩放到模型输入高度（H=64）

用法：
  py scripts/make_synthetic.py --num 60000 --out data/synthetic --seed 42
  py scripts/make_synthetic.py --num 200 --out data/synthetic_preview --seed 0
"""
import argparse
import json
import os
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from scipy.ndimage import gaussian_filter, map_coordinates

# ---------------------------------------------------------------------------
# 字体（本机 Windows 自带中文手写风格字体）
# ---------------------------------------------------------------------------
FONT_DIR = r"C:\Windows\Fonts"
FONTS = [
    ("STXINGKA", r"C:\Windows\Fonts\STXINGKA.TTF"),   # 华文行楷：最接近签名
    ("STKAITI",  r"C:\Windows\Fonts\STKAITI.TTF"),    # 华文楷体
    ("SIMKAI",   r"C:\Windows\Fonts\simkai.ttf"),     # 楷体
    ("STXINWEI", r"C:\Windows\Fonts\STXINWEI.TTF"),   # 华文新魏
    ("STLITI",   r"C:\Windows\Fonts\STLITI.TTF"),     # 华文隶书
    ("SIMFANG",  r"C:\Windows\Fonts\simfang.ttf"),    # 仿宋
    ("SIMYOU",   r"C:\Windows\Fonts\SIMYOU.TTF"),     # 幼圆
    ("SIMHEI",   r"C:\Windows\Fonts\simhei.ttf"),     # 黑体
]

# ---------------------------------------------------------------------------
# 姓名语料：百家姓（含复姓）+ 常用名用字
# ---------------------------------------------------------------------------
SURNAMES = [    "赵", "钱", "孙", "李", "周", "吴", "郑", "王", "冯", "陈", "褚", "卫", "蒋", "沈", "韩", "杨",
    "朱", "秦", "尤", "许", "何", "吕", "施", "张", "孔", "曹", "严", "华", "金", "魏", "陶", "姜",
    "戚", "谢", "邹", "喻", "柏", "水", "窦", "章", "云", "苏", "潘", "葛", "奚", "范", "彭", "郎",
    "鲁", "韦", "昌", "马", "苗", "凤", "花", "方", "俞", "任", "袁", "柳", "酆", "鲍", "史", "唐",
    "费", "廉", "岑", "薛", "雷", "贺", "倪", "汤", "滕", "殷", "罗", "毕", "郝", "邬", "安", "常",
    "乐", "于", "时", "傅", "皮", "卞", "齐", "康", "伍", "余", "元", "卜", "顾", "孟", "平", "黄",
    "和", "穆", "萧", "尹", "姚", "邵", "湛", "汪", "祁", "毛", "禹", "狄", "米", "贝", "明", "臧",
    "计", "伏", "成", "戴", "谈", "宋", "茅", "庞", "熊", "纪", "舒", "屈", "项", "祝", "董", "梁",
    "杜", "阮", "蓝", "闵", "席", "季", "麻", "强", "贾", "路", "娄", "危", "江", "童", "颜", "郭",
    "梅", "盛", "林", "刁", "钟", "徐", "邱", "骆", "高", "夏", "蔡", "田", "樊", "胡", "凌", "霍",
    "虞", "万", "支", "柯", "昝", "管", "卢", "莫", "经", "房", "裘", "缪", "干", "解", "应", "宗",
    "丁", "宣", "贲", "邓", "郁", "单", "杭", "洪", "包", "诸", "左", "石", "崔", "吉", "钮", "龚",
    "程", "嵇", "邢", "滑", "裴", "陆", "荣", "翁", "荀", "羊", "於", "惠", "甄", "曲", "家", "封",
    "芮", "羿", "储", "靳", "汲", "邴", "糜", "松", "井", "段", "富", "巫", "乌", "焦", "巴", "弓",
    "牧", "隗", "山", "谷", "车", "侯", "宓", "蓬", "全", "郗", "班", "仰", "秋", "仲", "伊", "宫",
    "宁", "仇", "栾", "暴", "甘", "钭", "厉", "戎", "祖", "武", "符", "刘", "景", "詹", "束", "龙",
    "叶", "幸", "司", "韶", "郜", "黎", "蓟", "薄", "印", "宿", "白", "怀", "蒲", "邰", "从", "鄂",
    "索", "咸", "籍", "赖", "卓", "蔺", "屠", "蒙", "池", "乔", "阴", "郁", "胥", "能", "苍", "双",
    "闻", "莘", "党", "翟", "谭", "贡", "劳", "逄", "姬", "申", "扶", "堵", "冉", "宰", "郦", "雍",
    "郤", "璩", "桑", "桂", "濮", "牛", "寿", "通", "边", "扈", "燕", "冀", "郏", "浦", "尚", "农",
    "温", "别", "庄", "晏", "柴", "瞿", "阎", "充", "慕", "连", "茹", "习", "宦", "艾", "鱼", "容",
    "向", "古", "易", "慎", "戈", "廖", "庾", "终", "暨", "居", "衡", "步", "都", "耿", "满", "弘",
    "匡", "国", "文", "寇", "广", "禄", "阙", "东", "欧", "殳", "沃", "利", "蔚", "越", "夔", "隆",
    "师", "巩", "厍", "聂", "晁", "勾", "敖", "融", "冷", "訾", "辛", "阚", "那", "简", "饶", "空",
    "曾", "毋", "沙", "乜", "养", "鞠", "须", "丰", "巢", "关", "蒯", "相", "查", "后", "荆", "红",
    "游", "竺", "权", "逯", "盖", "益", "桓", "公",
]
COMPOUND_SURNAMES = ["欧阳", "司马", "上官", "诸葛", "东方", "皇甫", "尉迟", "公羊", "澹台", "公冶",
                     "宗政", "濮阳", "淳于", "单于", "太叔", "申屠", "公孙", "仲孙", "轩辕", "令狐",
                     "钟离", "宇文", "长孙", "慕容", "鲜于", "闾丘", "司徒", "司空", "亓官", "司寇",
                     "子车", "颛孙", "端木", "巫马", "公西", "漆雕", "乐正", "壤驷", "公良", "拓跋",
                     "夹谷", "宰父", "谷梁", "段干", "百里", "东郭", "南门", "呼延", "归海", "羊舌",
                     "微生", "岳帅", "缑亢", "况后", "有琴", "梁丘", "左丘", "东门", "西门", "商牟",
                     "佘佴", "伯赏", "南宫", "墨哈", "谯笪", "年爱", "阳佟", "第五", "言福"]
GIVEN_CHARS = list(
    "伟刚勇毅俊峰强军平保东文辉力明永健世广志义兴良海山仁波宁贵福生龙元全国胜学祥才发武新利清飞彬富顺信子杰"
    "涛昌成康星光天达安岩中茂进林有坚和彪博诚先敬震振壮会思群豪心邦承乐绍功松善厚庆磊民友裕河哲江超浩亮政谦"
    "亨奇固之轮翰朗伯宏言若鸣朋斌梁栋维启克伦翔旭鹏泽晨辰士以建家致树炎德行时泰盛雄琛钧冠策腾楠榕风航弘秀娟"
    "英华慧巧美娜静淑惠珠翠雅芝玉萍红娥玲芬芳燕彩春菊兰凤洁梅琳素云莲真环雪荣爱妹霞香月莺媛艳瑞凡佳嘉琼勤珍"
    "贞莉桂娣叶璧璐娅琦晶妍茜秋珊莎锦黛青倩婷姣婉娴瑾颖露瑶怡婵雁蓓纨仪荷丹蓉眉君琴蕊薇菁梦岚苑婕馨瑗琰韵融"
    "园艺咏卿聪澜纯毓悦昭冰爽琬茗羽希宁欣飘育滢馥筠柔竹霭凝晓欢霄枫芸菲寒伊亚宜可姬舒影荔枝思丽欣怡"
)


def sample_name(rng: random.Random) -> str:
    """随机采样一个 2~4 字姓名（含少量复姓）。"""
    if rng.random() < 0.06:
        surname = rng.choice(COMPOUND_SURNAMES)
    else:
        surname = rng.choice(SURNAMES)
    n_given = rng.choices([1, 2], weights=[3, 6])[0]  # 2字名约33%, 3字名约67%
    given = "".join(rng.choice(GIVEN_CHARS) for _ in range(n_given))
    return surname + given


# ---------------------------------------------------------------------------
# 字符级渲染
# ---------------------------------------------------------------------------
def render_char_mask(char: str, font: ImageFont.FreeTypeFont, pad: int = 8):
    """渲染单字为 mask：墨迹=255(白)，背景=0(黑)。"""
    tmp = Image.new("L", (font.size * 2, font.size * 2), 0)
    d = ImageDraw.Draw(tmp)
    d.text((font.size // 2, font.size // 2), char, font=font, anchor="mm", fill=255)
    bbox = tmp.getbbox()
    if bbox is None:
        return None
    return tmp.crop(bbox)


def elastic_distort(img: np.ndarray, alpha: float, sigma: float, rng: random.Random):
    """弹性形变。img: 0/255 二值或灰度 float 数组。"""
    shape = img.shape
    npr = np.random.RandomState(rng.randrange(2 ** 31))
    dx = gaussian_filter((npr.random(shape) * 2 - 1), sigma) * alpha
    dy = gaussian_filter((npr.random(shape) * 2 - 1), sigma) * alpha
    x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    indices = np.reshape(y + dy, (-1, 1)), np.reshape(x + dx, (-1, 1))
    return map_coordinates(img, indices, order=1, mode="nearest").reshape(shape)


def render_signature(name: str, rng: random.Random, height: int = 128,
                     fonts: list = None, distort: int = 1, font_key: str = None) -> Image.Image:
    """生成一张签名灰度图（高度约 height 像素）。
    distort: 1=标准扰动 2=强扰动（留出配置测试用）。font_key 指定字体键。"""
    fonts = fonts or FONTS
    if font_key is not None:
        font_path = next(f[1] for f in fonts if f[0] == font_key)
    else:
        font_path = rng.choice(fonts)[1]
    font = ImageFont.truetype(font_path, rng.randint(56, 84))

    # 扰动档参数
    L = distort
    rot_r = (-9, 9) if L == 1 else (-16, 16)
    yjit_r = (-22, 22) if L == 1 else (-34, 34)
    shear_r = (0.25, 0.85) if L == 1 else (0.55, 1.0)     # (概率, 幅度)
    ela_r = (6, 14) if L == 1 else (10, 20)
    esig_r = (2.5, 4.5) if L == 1 else (2.0, 3.5)

    # 1) 逐字渲染
    char_masks = []
    for ch in name:
        m = render_char_mask(ch, font)
        if m is None:
            m = Image.new("L", (font.size, font.size), 255)
        char_masks.append(m)

    # 2) 组装：字符间随机重叠/高低错落（签名特征），画布为黑底白字
    overlap = rng.randint(-12, 14) if L == 1 else rng.randint(-6, 22)
    canvas_w = sum(m.width for m in char_masks) + max(0, -overlap) * (len(char_masks) - 1) + 60
    canvas_h = max(m.height for m in char_masks) + 80
    canvas = Image.new("L", (canvas_w, canvas_h), 0)
    x = 20
    for m in char_masks:
        y = (canvas_h - m.height) // 2 + rng.randint(*yjit_r)
        # 单字轻微旋转（expand 填充为黑底）
        m = m.rotate(rng.uniform(*rot_r), resample=Image.BICUBIC, expand=True)
        canvas.paste(m, (x, y), m)
        x += m.width - overlap

    # 3) 全局倾斜（连笔感）
    if rng.random() < shear_r[0]:
        shear = rng.uniform(-shear_r[1], shear_r[1])
        canvas = canvas.transform(canvas.size, Image.AFFINE,
                                  (1, shear, 0, 0, 1, 0), resample=Image.BICUBIC,
                                  fillcolor=0)
    bbox = canvas.getbbox()
    if bbox is None:
        return canvas
    canvas = canvas.crop(bbox)

    # 4) 笔画粗细变化：向随机目标墨量逼近（控制在原始 30%~180% 之间）
    arr = np.asarray(canvas).astype(np.float32)
    thr = rng.uniform(140, 200)
    bw = (arr > thr).astype(np.uint8)  # 1 = ink
    kern = rng.randint(1, 2)
    from scipy.ndimage import binary_dilation, binary_erosion
    bw0_sum = float(bw.sum())
    target = bw0_sum * rng.uniform(0.5, 1.6)
    for _ in range(4):
        if bw.sum() > target:
            tmp = binary_erosion(bw, iterations=kern)
        else:
            tmp = binary_dilation(bw, iterations=kern)
        # 墨量越界则停止，防止笔画消失或糊成一团
        if tmp.sum() < bw0_sum * 0.30 or tmp.sum() > bw0_sum * 1.80:
            break
        bw = tmp
    bw = bw.astype(np.float32)

    # 5) 弹性形变
    if rng.random() < 0.9:
        bw = elastic_distort(bw, alpha=rng.uniform(*ela_r), sigma=rng.uniform(*esig_r), rng=rng)

    # 6) 墨迹晕染：轻微模糊后再二值化
    img = Image.fromarray((1 - bw) * 255).convert("L")
    if rng.random() < 0.7:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 1.3)))
    ink = np.asarray(img).astype(np.float32)
    ink = 255 - ink

    # 7) 随机喷溅墨点
    n_dots = rng.randint(0, 40)
    npr = np.random.RandomState(rng.randrange(2 ** 31))
    ys = npr.randint(0, ink.shape[0], n_dots)
    xs = npr.randint(0, ink.shape[1], n_dots)
    ink[ys, xs] = np.maximum(ink[ys, xs], npr.uniform(60, 255, n_dots))

    # 8) 背景：白底 + 轻噪声/斑点/隐约横线
    bg = np.full_like(ink, 255.0)
    npr = np.random.RandomState(rng.randrange(2 ** 31))
    noise = npr.normal(0, 6, ink.shape)
    bg = np.clip(bg + noise, 0, 255)
    if rng.random() < 0.15:  # 纸张横线
        for _ in range(rng.randint(1, 3)):
            y = rng.randint(0, bg.shape[0])
            bg[max(0, y - 1):y + 2, :] -= rng.uniform(10, 40)
    if rng.random() < 0.2:  # 轻微斑块
        y0, x0 = rng.randint(0, bg.shape[0] // 2), rng.randint(0, bg.shape[1] // 2)
        patch = gaussian_filter(npr.random((bg.shape[0] // 2, bg.shape[1] // 2)) * 60, 8)
        bg[y0:y0 + patch.shape[0], x0:x0 + patch.shape[1]] -= patch
    out = np.clip(bg - ink, 0, 255).astype(np.uint8)

    # 9) 统一高度并裁剪
    img = Image.fromarray(out, "L")
    w = max(1, int(img.width * height / img.height))
    img = img.resize((w, height), Image.LANCZOS)
    return img


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num", type=int, default=60000)
    ap.add_argument("--out", type=str, default=r"data/synthetic")
    ap.add_argument("--height", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fonts", type=str, default=None,
                    help="逗号分隔的字体键白名单（默认全部）。留出字体测试用：训练集排除部分字体")
    ap.add_argument("--exclude-names", type=str, default=None,
                    help="文件路径：每行一个姓名，生成时跳过（保证集合间姓名不重叠）")
    ap.add_argument("--distort", type=int, default=1, choices=[1, 2],
                    help="扰动强度档：1=标准 2=强（更大弹性形变/旋转/错落）")
    ap.add_argument("--preview-grid", action="store_true", help="额外输出一张预览拼图")
    args = ap.parse_args()

    # 字体白名单
    if args.fonts:
        keys = set(args.fonts.split(","))
        fonts = [f for f in FONTS if f[0] in keys]
        if len(fonts) != len(keys):
            missing = keys - {f[0] for f in fonts}
            raise SystemExit(f"未知字体键: {missing}，可用: {[f[0] for f in FONTS]}")
    else:
        fonts = list(FONTS)

    # 排除姓名
    exclude = set()
    if args.exclude_names:
        with open(args.exclude_names, "r", encoding="utf-8") as f:
            exclude = {ln.strip() for ln in f if ln.strip()}

    rng = random.Random(args.seed)
    img_dir = os.path.join(args.out, "images")
    os.makedirs(img_dir, exist_ok=True)

    manifest = []
    preview = []
    attempts = 0
    while len(manifest) < args.num:
        attempts += 1
        if attempts > args.num * 50:
            raise SystemExit("姓名采样空间不足，无法避开排除名单")
        name = sample_name(rng)
        if name in exclude:
            continue
        font_key = rng.choice(fonts)[0]
        img = render_signature(name, rng, height=args.height, fonts=fonts,
                               distort=args.distort, font_key=font_key)
        fn = f"syn_{len(manifest):06d}.png"
        img.save(os.path.join(img_dir, fn))
        manifest.append({"image": fn, "text": name, "font": font_key, "distort": args.distort})
        if len(preview) < 40:
            preview.append(img)

    with open(os.path.join(args.out, "labels.jsonl"), "w", encoding="utf-8") as f:
        for rec in manifest:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # 预览拼图
    if args.preview_grid or args.num <= 200:
        cols = 10
        rows = (len(preview) + cols - 1) // cols
        cell_h = args.height + 16
        cell_w = max(p.width for p in preview) + 12
        grid = Image.new("L", (cols * cell_w, rows * cell_h), 255)
        for k, p in enumerate(preview):
            r, c = divmod(k, cols)
            grid.paste(p, (c * cell_w + 6, r * cell_h + 8))
        grid.save(os.path.join(args.out, "preview_grid.png"))

    # 统计
    texts = [m["text"] for m in manifest]
    lens = [len(t) for t in texts]
    print(f"generated {len(manifest)} samples -> {img_dir}")
    print(f"name length dist: " + ", ".join(f"{l}字:{lens.count(l)}" for l in sorted(set(lens))))
    print(f"unique names: {len(set(texts))}")
    print("preview: preview_grid.png")


if __name__ == "__main__":
    main()
