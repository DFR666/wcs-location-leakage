"""
P1 补充实验：亚洲象留一位点交叉验证 + 象类子分类器的背景依赖定量分析。

分为两部分，可单独运行：

  --part loso   亚洲象留一位点交叉验证（LOSO）
      11 个相机点位各留出一次，训练二分类器（亚洲象 vs 非洲象）只在其余点位上，
      在留出的那个点位上测试。用来回答："位点划分后亚洲象 0.70 的 F1，
      到底是位点间方差的平均值，还是靠某个点位撑起来的？"
      原有评估只在 2 个测试点位上算均值，掩盖了点位间差异。

  --part qual   背景依赖的定量分析（不需要 MegaDetector）
      (1) 遮挡测试：把输入图像的中央区域涂黑 / 把外围涂黑，分别测量
          亚洲象召回率的变化。背景依赖强的模型，涂黑外围会大幅掉分。
      (2) Grad-CAM 质量分布：计算热图中落在中央框内 vs 外围的注意力占比。

用法：
    python p1_experiments.py --part loso
    python p1_experiments.py --part qual --seed 42
    python p1_experiments.py --part all
"""

import os
import re
import json
import time
import random
import argparse
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from torchvision.transforms import functional as TF
from sklearn.metrics import f1_score, accuracy_score
from tqdm import tqdm

SPLIT_DIR = "allclass_site_split"
OUT_DIR = "p1_results"

IMAGE_SIZE = 320
BATCH_SIZE = 32
EPOCHS = 30
LR = 1e-3
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 4
USE_AMP = True

ASIAN = "149"
AFRICAN = "90"
VALID_EXT = (".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp")
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
SITE_PATTERN = re.compile(r"animals_(\d+)_\d+")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def site_of(path):
    m = SITE_PATTERN.match(os.path.basename(path))
    return m.group(1) if m else None


def collect(catid, splits=("train", "val", "test")):
    """收集某个类别在指定 split 中的全部图片路径。"""
    out = []
    for split in splits:
        folder = os.path.join(SPLIT_DIR, split, catid)
        if not os.path.isdir(folder):
            continue
        for f in os.listdir(folder):
            if f.lower().endswith(VALID_EXT):
                out.append(os.path.join(folder, f))
    return out


def eval_transform(size=IMAGE_SIZE):
    return transforms.Compose([
        transforms.Resize(int(size * 1.14)),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def train_transform(size=IMAGE_SIZE):
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


class PathLabelDataset(Dataset):
    """entries: [(path, label), ...]（可选 transform 覆盖，用于遮挡实验）"""

    def __init__(self, entries, transform):
        self.entries = entries
        self.transform = transform

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        path, label = self.entries[idx]
        image = Image.open(path).convert("RGB")
        return self.transform(image), label


def build_model():
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model.to(DEVICE)


def balanced_sampler(entries):
    counts = np.bincount([l for _, l in entries], minlength=2).astype(np.float64)
    counts[counts == 0] = 1.0
    w = [1.0 / counts[l] for _, l in entries]
    return torch.utils.data.WeightedRandomSampler(w, num_samples=len(entries), replacement=True)


def train_binary(entries, tag, epochs=EPOCHS):
    """固定 epoch 训练一个二分类器，返回模型。"""
    ds = PathLabelDataset(entries, train_transform())
    sampler = balanced_sampler(entries)
    loader = DataLoader(ds, batch_size=min(BATCH_SIZE, max(2, len(entries) // 4)),
                        sampler=sampler, num_workers=NUM_WORKERS, pin_memory=True, drop_last=False)

    model = build_model()
    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for epoch in range(epochs):
        model.train()
        for images, labels in loader:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=USE_AMP):
                loss = criterion(model(images), labels)
            loss.backward()
            opt.step()
        sch.step()
    return model


def predict(model, entries, transform=None):
    transform = transform or eval_transform()
    ds = PathLabelDataset(entries, transform)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=True)
    model.eval()
    preds = []
    with torch.no_grad():
        for images, _ in loader:
            images = images.to(DEVICE, non_blocking=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=USE_AMP):
                logits = model(images)
            preds.extend(logits.argmax(dim=1).cpu().numpy().tolist())
    return preds


# ---------------------------------------------------------------- Part A: LOSO
def run_loso(epochs=EPOCHS, seed=42):
    set_seed(seed)
    os.makedirs(OUT_DIR, exist_ok=True)

    asian = collect(ASIAN)
    african = collect(AFRICAN)
    print(f"亚洲象 {len(asian)} 张，非洲象 {len(african)} 张")

    sites = defaultdict(list)
    for p in asian:
        s = site_of(p)
        if s is not None:
            sites[s].append(p)
    site_ids = sorted(sites)
    print(f"亚洲象点位数: {len(site_ids)}，各点位图像数: "
          f"{ {s: len(v) for s, v in sorted(sites.items(), key=lambda kv: -len(kv[1]))} }")

    # 每个 fold 用固定数量的非洲象做负例，负例从全部非洲象里按固定种子抽
    rng = random.Random(seed)
    folds = []
    for held in site_ids:
        test_asian = sites[held]
        train_asian = [p for s in site_ids if s != held for p in sites[s]]

        n_neg_train = len(train_asian)          # 训练时两类平衡
        n_neg_test = max(10, len(test_asian))   # 测试时两类也大致平衡
        train_african = rng.sample(african, min(n_neg_train, len(african)))
        test_african = rng.sample(african, min(n_neg_test, len(african)))

        train_entries = [(p, 0) for p in train_asian] + [(p, 1) for p in train_african]
        test_entries = [(p, 0) for p in test_asian] + [(p, 1) for p in test_african]

        t0 = time.time()
        model = train_binary(train_entries, f"loso-{held}", epochs=epochs)
        preds = predict(model, test_entries)
        labels = [l for _, l in test_entries]

        asian_recall = accuracy_score([0] * len(test_asian),
                                      [p for p, (_, l) in zip(preds, test_entries) if l == 0])
        bal_acc = accuracy_score(labels, preds)
        f1 = f1_score(labels, preds, average="binary", pos_label=0)

        folds.append({"held_out_site": held, "n_test_asian": len(test_asian),
                      "asian_recall": asian_recall, "balanced_accuracy": bal_acc,
                      "asian_f1": f1, "seconds": round(time.time() - t0, 1)})
        print(f"  留出点位 {held}: 亚洲象 {len(test_asian):3d} 张 | "
              f"召回={asian_recall:.3f}  平衡准确率={bal_acc:.3f}  Asian F1={f1:.3f} "
              f"({folds[-1]['seconds']}s)")

    rec = np.array([f["asian_recall"] for f in folds])
    f1s = np.array([f["asian_f1"] for f in folds])
    summary = {
        "part": "loso",
        "n_folds": len(folds),
        "asian_recall_mean": float(rec.mean()), "asian_recall_std": float(rec.std()),
        "asian_recall_min": float(rec.min()), "asian_recall_max": float(rec.max()),
        "asian_f1_mean": float(f1s.mean()), "asian_f1_std": float(f1s.std()),
        "folds": folds,
    }
    with open(os.path.join(OUT_DIR, "loso_asian_elephant.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n离位点交叉验证汇总：亚洲象召回 {rec.mean():.3f} ± {rec.std():.3f} "
          f"(最低 {rec.min():.3f}, 最高 {rec.max():.3f})")
    print(f"已保存: {os.path.join(OUT_DIR, 'loso_asian_elephant.json')}")
    return summary


# ---------------------------------------------------------------- Part B: 定性/定量
def gradcam(model, tensor):
    """对单张图像计算 Grad-CAM，返回归一化热图 (H, W) numpy。"""
    acts, grads = {}, {}
    layer = model.layer4

    def fwd_hook(m, i, o):
        acts['a'] = o.detach()

    def bwd_hook(m, gi, go):
        grads['g'] = go[0].detach()

    h1 = layer.register_forward_hook(fwd_hook)
    h2 = layer.register_full_backward_hook(bwd_hook)
    try:
        model.eval()
        model.zero_grad()
        out = model(tensor.to(DEVICE))
        cls = out.argmax(dim=1)
        out[0, cls].backward()
        a, g = acts['a'][0], grads['g'][0]
        w = g.mean(dim=(1, 2), keepdim=True)
        cam = (w * a).sum(0).clamp(min=0)
        cam = cam / (cam.max() + 1e-8)
        return cam.cpu().numpy(), int(cls.item())
    finally:
        h1.remove()
        h2.remove()


def center_fraction(cam, center_ratio=0.5):
    """热图质量落在中央框内的比例。"""
    h, w = cam.shape
    ch, cw = int(h * center_ratio), int(w * center_ratio)
    r0, c0 = (h - ch) // 2, (w - cw) // 2
    total = cam.sum() + 1e-8
    inner = cam[r0:r0 + ch, c0:c0 + cw].sum()
    return float(inner / total)


class OccludedDataset(Dataset):
    """对图像施加遮挡，四种模式：

    center25  : 遮中央方框，占全图 25% 面积（目标：动物主体所在区域）
    border25  : 遮最外圈边框，占全图 25% 面积（等面积对照，考验背景）
    border75  : 遮中央 50% 以外的全部区域，占 75% 面积（原版，扰动过大仅作参考）
    random25  : 随机位置遮一个占 25% 面积的方框（等面积、等形状的对照）

    关键对照是 center25 vs border25 vs random25：三者遮挡面积完全相同（25%），
    形状也相同（方框），唯一差别是位置。若 border25 掉分显著多于 center25 和
    random25，才能排除"遮挡面积大导致分布漂移"这一替代解释。
    """

    def __init__(self, entries, mode, size=IMAGE_SIZE, ratio=0.5, seed=0):
        self.entries = entries
        self.mode = mode
        self.size = size
        self.ratio = ratio
        self.seed = seed
        self.base = eval_transform(size)

    def __len__(self):
        return len(self.entries)

    def _random_offset(self, idx, s, c):
        rng = random.Random(self.seed * 1000003 + idx)
        return rng.randint(0, s - c), rng.randint(0, s - c)

    def __getitem__(self, idx):
        path, label = self.entries[idx]
        image = Image.open(path).convert("RGB")
        t = self.base(image)
        s = t.shape[-1]

        if self.mode == "center25":
            c = int(s * self.ratio)                 # 边长 50% → 面积 25%
            r0 = (s - c) // 2
            t[:, r0:r0 + c, r0:r0 + c] = 0.0

        elif self.mode == "border25":
            # 等面积外框：面积 = 1-(1-2m)^2 = 0.25 → m ≈ 0.067
            m = int(round(s * (1 - 0.75 ** 0.5) / 2))
            t[:, :m, :] = 0.0
            t[:, s - m:, :] = 0.0
            t[:, :, :m] = 0.0
            t[:, :, s - m:] = 0.0

        elif self.mode == "border75":
            c = int(s * self.ratio)
            r0 = (s - c) // 2
            t[:, :r0, :] = 0.0
            t[:, r0 + c:, :] = 0.0
            t[:, :, :r0] = 0.0
            t[:, :, r0 + c:] = 0.0

        elif self.mode == "random25":
            c = int(s * self.ratio)
            r0, c0 = self._random_offset(idx, s, c)
            t[:, r0:r0 + c, c0:c0 + c] = 0.0

        return t, label


def run_qual(seed=42, n_gradcam=120, epochs=EPOCHS):
    set_seed(seed)
    os.makedirs(OUT_DIR, exist_ok=True)

    train_entries = [(p, 0) for p in collect(ASIAN, ("train", "val"))] + \
                    [(p, 1) for p in collect(AFRICAN, ("train", "val"))]
    test_asian = [(p, 0) for p in collect(ASIAN, ("test",))]
    test_african = [(p, 1) for p in collect(AFRICAN, ("test",))]
    print(f"训练 {len(train_entries)} 张（含 {len(test_asian)} 张亚洲象测试图）")

    print("训练二分类器...")
    model = train_binary(train_entries, "qual", epochs=epochs)

    # --- 基线 ---
    base_preds = predict(model, test_asian + test_african)
    labels = [l for _, l in test_asian + test_african]
    base_asian_recall = accuracy_score([0] * len(test_asian), base_preds[:len(test_asian)])
    base_acc = accuracy_score(labels, base_preds)
    print(f"  原始：亚洲象召回 {base_asian_recall:.3f}，整体准确率 {base_acc:.3f}")

    # --- 遮挡测试（center25 / border25 / random25 三者等面积，border75 仅作参考）---
    occ = {}
    mode_area = {"center25": 0.25, "border25": 0.25, "random25": 0.25, "border75": 0.75}
    for mode in ("center25", "border25", "random25", "border75"):
        ds = OccludedDataset(test_asian + test_african, mode, seed=seed)
        loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=True)
        model.eval()
        preds = []
        with torch.no_grad():
            for images, _ in loader:
                images = images.to(DEVICE, non_blocking=True)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=USE_AMP):
                    preds.extend(model(images).argmax(dim=1).cpu().numpy().tolist())
        rec = accuracy_score([0] * len(test_asian), preds[:len(test_asian)])
        acc = accuracy_score(labels, preds)
        occ[mode] = {"masked_area_fraction": mode_area[mode],
                     "asian_recall": rec, "overall_accuracy": acc,
                     "asian_recall_drop": rec - base_asian_recall,
                     "overall_accuracy_drop": acc - base_acc}
        print(f"  遮挡 {mode:9s}(面积 {mode_area[mode]:.0%})：亚洲象召回 {rec:.3f} "
              f"({rec - base_asian_recall:+.3f})，整体准确率 {acc:.3f} ({acc - base_acc:+.3f})")

    # --- Grad-CAM 质量分布 ---
    rng = random.Random(seed)
    sample = rng.sample(test_asian + test_african, min(n_gradcam, len(test_asian) + len(test_african)))
    tf = eval_transform()
    fracs = []
    print(f"计算 Grad-CAM（{len(sample)} 张）...")
    for path, _ in tqdm(sample, leave=False):
        image = Image.open(path).convert("RGB")
        tensor = tf(image).unsqueeze(0)
        cam, _ = gradcam(model, tensor)
        fracs.append(center_fraction(cam))
    fracs = np.array(fracs)

    summary = {
        "part": "qual", "seed": seed,
        "baseline": {"asian_recall": base_asian_recall, "overall_accuracy": base_acc},
        "occlusion": occ,
        "gradcam_center_mass": {
            "n_images": len(fracs),
            "mean": float(fracs.mean()), "std": float(fracs.std()),
            "median": float(np.median(fracs)),
            "share_below_0p25": float((fracs < 0.25).mean()),
        },
        "note": "center_fraction 为 Grad-CAM 质量落在中央 50% 框内的比例；"
                "中央框面积仅占全图 25%，若模型只关注动物主体，该值应明显高于 0.25，"
                "均匀分布时为 0.25，明显低于 0.25 表示注意力被推向外围。"
                "遮挡实验中 center25 / border25 / random25 遮挡面积与形状完全相同（25%、方框），"
                "仅位置不同；border25 掉分显著大于另外两者，才可归因于背景依赖而非遮挡面积效应。",
        "occlusion_design": "等面积对照：center25 vs border25 vs random25 均为 25% 面积方框，"
                            "border75(75%) 仅作参考，不应单独用于归因。",
    }
    with open(os.path.join(OUT_DIR, f"qual_seed{seed}.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nGrad-CAM 中央框注意力占比：{fracs.mean():.3f} ± {fracs.std():.3f}")
    print(f"（中央框仅占全图面积 25%，若纯粹关注动物主体应显著高于 0.25）")
    print(f"已保存: {os.path.join(OUT_DIR, f'qual_seed{seed}.json')}")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["loso", "qual", "all"], default="all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()

    print(f"设备: {DEVICE}")
    if args.part in ("loso", "all"):
        print("\n" + "=" * 66 + "\nPart A: 亚洲象留一位点交叉验证\n" + "=" * 66)
        run_loso(epochs=args.epochs, seed=args.seed)
    if args.part in ("qual", "all"):
        print("\n" + "=" * 66 + "\nPart B: 背景依赖定量分析\n" + "=" * 66)
        run_qual(seed=args.seed, epochs=args.epochs)


if __name__ == "__main__":
    main()
