"""
P0 主实验：4 个配置 × 3 个种子，全部在**点位级划分**的数据上训练与评估。

设计成一条递进的消融链，每往下一步只多一个变量：
    baseline        8类, 普通交叉熵, 无均衡采样, 224       —— 原始对照
    single_bal      8类, 普通交叉熵, 均衡采样,  224       —— +均衡采样
    single_bal_320  8类, 普通交叉熵, 均衡采样,  320       —— +分辨率
    hierarchical    阶段一7类(均衡,224) + 阶段二二分类(均衡,320) —— +层级结构/额外容量

关键协议（与论文修订版一致）：
  * 固定 30 epoch，**不按验证集挑 checkpoint**，直接使用最后一个 epoch 的模型。
    原因：8 个类里有 5 个类的验证集只有 1 个相机点位，用 val_acc 选模型等于
    "在一个位点上挑模型、去另外几个位点上考试"，本身就是选择偏差。
    验证集只用于记录训练曲线，不参与任何模型选择。
  * 所有配置使用完全相同的训练/验证/测试文件清单。
  * 每个配置 × 每个种子保存逐类指标、混淆所需的原始预测，便于事后重算。

用法：
    python p0_experiments.py --smoke                       # 10 秒自检，不产出正式结果
    python p0_experiments.py                               # 正式跑：site-clean 协议，4配置×3种子
    python p0_experiments.py --split-dir images_split --tag leaky   # 泄漏协议（补齐 2x2 表）
    python p0_experiments.py --configs baseline --seeds 42          # 只跑某个配置
"""

import os
import json
import time
import argparse
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models
from PIL import Image
from sklearn.metrics import classification_report, f1_score
from tqdm import tqdm

# ---------------------------------------------------------------- 全局设置
SPLIT_DIR = "allclass_site_split"
OUT_DIR = "p0_results"
OUT_TAG = "siteclean"

SEEDS = [42, 123, 2024]
IMAGE_SIZE = 224
STAGE2_SIZE = 320
BATCH_SIZE = 32
EPOCHS = 30
LR = 1e-3
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 4
USE_AMP = True

ASIAN_ELEPHANT = "149"
AFRICAN_ELEPHANT = "90"
ELEPHANT_GROUP = "elephant"

VALID_EXT = (".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp")
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- 工具函数
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def list_class_files(split):
    """返回 ([(path, catid), ...], sorted_catids)。catid 顺序在三个 split 间保持一致。"""
    root = os.path.join(SPLIT_DIR, split)
    catids = sorted(os.listdir(root))
    items = []
    for catid in catids:
        folder = os.path.join(root, catid)
        for fname in os.listdir(folder):
            if fname.lower().endswith(VALID_EXT):
                items.append((os.path.join(folder, fname), catid))
    return items, catids


# ---------------------------------------------------------------- 数据集
class FileListDataset(Dataset):
    """给定 [(path, label), ...] 与 transform，返回 (image, label)。"""

    def __init__(self, entries, transform):
        self.entries = entries
        self.transform = transform

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        path, label = self.entries[idx]
        image = Image.open(path).convert("RGB")
        return self.transform(image), label


def build_8class_entries(items, catids):
    """8 类：catid -> 0..7 的索引（按 catids 的排序顺序）。"""
    idx = {c: i for i, c in enumerate(catids)}
    return [(p, idx[c]) for p, c in items]


def build_7class_entries(items, catids):
    """阶段一：两个象类合并成一个 'elephant' 超类，其余保持。"""
    names = [c for c in catids if c not in (ASIAN_ELEPHANT, AFRICAN_ELEPHANT)] + [ELEPHANT_GROUP]
    idx = {c: i for i, c in enumerate(names)}
    out = []
    for p, c in items:
        out.append((p, idx[ELEPHANT_GROUP] if c in (ASIAN_ELEPHANT, AFRICAN_ELEPHANT) else idx[c]))
    return out, names


def build_elephant_entries(items):
    """阶段二：只保留象类图像，0=亚洲象, 1=非洲象。"""
    out = []
    for p, c in items:
        if c == ASIAN_ELEPHANT:
            out.append((p, 0))
        elif c == AFRICAN_ELEPHANT:
            out.append((p, 1))
    return out


# ---------------------------------------------------------------- 数据增强
def train_transform(size, scale=(0.8, 1.0), rotation=0, jitter=0.2):
    ops = [
        transforms.RandomResizedCrop(size, scale=scale),
        transforms.RandomHorizontalFlip(),
    ]
    if rotation > 0:
        ops.append(transforms.RandomRotation(degrees=rotation))
    ops += [
        transforms.ColorJitter(brightness=jitter, contrast=jitter, saturation=jitter),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]
    return transforms.Compose(ops)


def eval_transform(size):
    return transforms.Compose([
        transforms.Resize(int(size * 1.14)),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def make_balanced_sampler(entries, num_classes):
    counts = np.bincount([l for _, l in entries], minlength=num_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    weights = [1.0 / counts[l] for _, l in entries]
    return WeightedRandomSampler(weights, num_samples=len(entries), replacement=True)


# ---------------------------------------------------------------- 模型 / 训练
def build_resnet18(num_classes):
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model.to(DEVICE)


def run_epoch(model, loader, criterion, optimizer=None, desc=""):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    total_loss, total_correct, total_n = 0.0, 0, 0
    preds_all, labels_all = [], []
    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for images, labels in tqdm(loader, leave=False, desc=desc):
            images, labels = images.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
            if is_train:
                optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=USE_AMP):
                outputs = model(images)
                loss = criterion(outputs, labels)
            if is_train:
                loss.backward()
                optimizer.step()
            preds = outputs.argmax(dim=1)
            total_loss += loss.item() * images.size(0)
            total_correct += (preds == labels).sum().item()
            total_n += images.size(0)
            preds_all.extend(preds.detach().cpu().numpy().tolist())
            labels_all.extend(labels.detach().cpu().numpy().tolist())
    macro_f1 = f1_score(labels_all, preds_all, average="macro")
    return total_loss / total_n, total_correct / total_n, macro_f1, preds_all, labels_all


def train_single_stage(entries, val_entries, num_classes, size, seed, tag):
    """固定 epoch 训练，返回最终模型（不做 checkpoint 选择）。"""
    tr_ds = FileListDataset(entries, train_transform(size))
    va_ds = FileListDataset(val_entries, eval_transform(size))

    tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True,
                           num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)
    va_loader = DataLoader(va_ds, batch_size=BATCH_SIZE, shuffle=False,
                           num_workers=NUM_WORKERS, pin_memory=True)

    model = build_resnet18(num_classes)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    for epoch in range(1, EPOCHS + 1):
        run_epoch(model, tr_loader, criterion, optimizer, desc=f"{tag} ep{epoch}")
        scheduler.step()
        if epoch % 10 == 0 or epoch == EPOCHS:
            _, va_acc, va_f1, _, _ = run_epoch(model, va_loader, criterion, desc=f"{tag} val")
            print(f"    [{tag}] epoch {epoch}/{EPOCHS} | val_acc={va_acc:.4f} val_macroF1={va_f1:.4f}")
    return model


def predict_single_stage(model, entries, size, desc):
    ds = FileListDataset(entries, eval_transform(size))
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=True)
    model.eval()
    preds_all = []
    with torch.no_grad():
        for images, _ in tqdm(loader, leave=False, desc=desc):
            images = images.to(DEVICE, non_blocking=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=USE_AMP):
                logits = model(images)
            preds_all.extend(logits.argmax(dim=1).cpu().numpy().tolist())
    return preds_all


# ---------------------------------------------------------------- 层级推理
def predict_hierarchical(stage1, stage2, entries, catids, elephant_group_idx, s1_to_catid):
    """阶段一粗分类 -> 判为象的送阶段二 -> 合成 8 类最终预测。"""
    ds1 = FileListDataset(entries, eval_transform(IMAGE_SIZE))
    ds2 = FileListDataset(entries, eval_transform(STAGE2_SIZE))
    ld1 = DataLoader(ds1, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    ld2 = DataLoader(ds2, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    stage1.eval()
    stage2.eval()

    asian_idx = catids.index(ASIAN_ELEPHANT)
    african_idx = catids.index(AFRICAN_ELEPHANT)

    final_preds, routed_flags = [], []
    with torch.no_grad():
        for (img1, _), (img2, _) in tqdm(zip(ld1, ld2), total=len(ld1),
                                         desc="hierarchical inference", leave=False):
            img1 = img1.to(DEVICE, non_blocking=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=USE_AMP):
                s1_pred = stage1(img1).argmax(dim=1).cpu()
            batch_final = []
            elephant_positions = (s1_pred == elephant_group_idx).nonzero(as_tuple=True)[0]
            s2_map = {}  # 必须每个 batch 重置，否则整批无象时会串用上一批的结果

            # 只对判定为象的样本跑阶段二，其余直接映射回 8 类标签
            if len(elephant_positions) > 0:
                img2 = img2.to(DEVICE, non_blocking=True)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=USE_AMP):
                    s2_pred = stage2(img2[elephant_positions]).argmax(dim=1).cpu()
                s2_map = {int(p): (asian_idx if int(v) == 0 else african_idx)
                          for p, v in zip(elephant_positions.tolist(), s2_pred.tolist())}

            for i, p in enumerate(s1_pred.tolist()):
                if i in s2_map:
                    batch_final.append(s2_map[i])
                    routed_flags.append(1)
                else:
                    batch_final.append(s1_to_catid[p])
                    routed_flags.append(0)
            final_preds.extend(batch_final)
    return final_preds, routed_flags


# ---------------------------------------------------------------- 主流程
def evaluate_and_save(config, seed, preds, labels, catids, extra=None, elapsed=None):
    rep = classification_report(labels, preds, labels=list(range(len(catids))),
                                target_names=catids, digits=4, zero_division=0,
                                output_dict=True)
    acc = float(np.mean(np.array(preds) == np.array(labels)))
    macro_f1 = f1_score(labels, preds, average="macro")

    result = {
        "config": config,
        "seed": seed,
        "protocol": OUT_TAG,
        "split_dir": SPLIT_DIR,
        "test_accuracy": acc,
        "test_macro_f1": macro_f1,
        "per_class": {c: {k: rep[c][k] for k in ("precision", "recall", "f1-score", "support")}
                      for c in catids},
        "train_seconds": round(elapsed, 1) if elapsed else None,
    }
    if extra:
        result.update(extra)

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{OUT_TAG}_{config}_seed{seed}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    # 保存原始预测，便于事后画混淆矩阵而无需重训
    np.savez_compressed(os.path.join(OUT_DIR, f"{OUT_TAG}_{config}_seed{seed}_preds.npz"),
                        preds=np.array(preds), labels=np.array(labels), catids=np.array(catids))
    return result


def run_config(config, seed, entries_train, entries_val, entries_test, catids, smoke=False):
    set_seed(seed)
    t0 = time.time()

    if config == "hierarchical":
        e7_tr, names7 = build_7class_entries(entries_train, catids)
        e7_va, _ = build_7class_entries(entries_val, catids)
        elephant_group_idx = names7.index(ELEPHANT_GROUP)
        s1_to_catid = {i: catids.index(c) for c, i in
                       zip([c for c in catids if c not in (ASIAN_ELEPHANT, AFRICAN_ELEPHANT)],
                           range(len(names7) - 1))}

        print(f"  [seed{seed}] stage1: {len(e7_tr)} train / {len(e7_va)} val, 7 classes")
        stage1 = train_single_stage(e7_tr, e7_va, len(names7), IMAGE_SIZE, seed, "s1")

        e2_tr = build_elephant_entries(entries_train)
        e2_va = build_elephant_entries(entries_val)
        print(f"  [seed{seed}] stage2: {len(e2_tr)} train / {len(e2_va)} val, binary")
        stage2 = train_single_stage(e2_tr, e2_va, 2, STAGE2_SIZE, seed, "s2")

        preds, routed = predict_hierarchical(stage1, stage2, entries_test, catids,
                                             elephant_group_idx, s1_to_catid)
        labels = [catids.index(c) for _, c in entries_test]

        # 补充级联路由指标（审稿人会问）
        true_elephant = [c in (ASIAN_ELEPHANT, AFRICAN_ELEPHANT) for _, c in entries_test]
        routed = np.array(routed).astype(bool)
        true_e = np.array(true_elephant)
        extra = {
            "routing": {
                "frac_routed_to_stage2": float(routed.mean()),
                "stage1_elephant_recall": float(routed[true_e].mean()) if true_e.any() else None,
                "stage1_elephant_precision": float(true_e[routed].mean()) if routed.any() else None,
                "n_test_images": int(len(preds)),
            }
        }
    else:
        sampler = None
        # 注意：list_class_files 返回的是 (path, catid字符串)，必须转成 0..7 的整数标签，
        # 否则默认 collate 会把标签拼成 list[str]，无法 .to(device)
        tr_ds_entries = build_8class_entries(entries_train, catids)
        va_ds_entries = build_8class_entries(entries_val, catids)
        num_classes = len(catids)

        tr_transform = train_transform(320 if config == "single_bal_320" else IMAGE_SIZE)
        tr_ds = FileListDataset(tr_ds_entries, tr_transform)
        va_ds = FileListDataset(va_ds_entries,
                                eval_transform(320 if config == "single_bal_320" else IMAGE_SIZE))

        if config in ("single_bal", "single_bal_320"):
            sampler = make_balanced_sampler(tr_ds_entries, num_classes)

        tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, sampler=sampler,
                               shuffle=(sampler is None), num_workers=NUM_WORKERS,
                               pin_memory=True, drop_last=True)
        va_loader = DataLoader(va_ds, batch_size=BATCH_SIZE, shuffle=False,
                               num_workers=NUM_WORKERS, pin_memory=True)

        model = build_resnet18(num_classes)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

        size = 320 if config == "single_bal_320" else IMAGE_SIZE
        print(f"  [seed{seed}] {config}: {len(tr_ds_entries)} train / {len(entries_val)} val, "
              f"{num_classes} classes @ {size}px, balanced={sampler is not None}")
        for epoch in range(1, EPOCHS + 1):
            run_epoch(model, tr_loader, criterion, optimizer, desc=f"{config} ep{epoch}")
            scheduler.step()
            if epoch % 10 == 0 or epoch == EPOCHS:
                _, va_acc, va_f1, _, _ = run_epoch(model, va_loader, criterion, desc="val")
                print(f"    [{config}] epoch {epoch}/{EPOCHS} | val_acc={va_acc:.4f} "
                      f"val_macroF1={va_f1:.4f}")

        preds = predict_single_stage(model, build_8class_entries(entries_test, catids),
                                     size, "test inference")
        labels = [catids.index(c) for _, c in entries_test]
        extra = None

    return evaluate_and_save(config, seed, preds, labels, catids,
                             extra=extra, elapsed=time.time() - t0)


def summarize():
    """汇总 p0_results 下所有结果，输出 mean ± SD 表和 CSV。"""
    files = [f for f in os.listdir(OUT_DIR)
             if f.startswith(OUT_TAG) and f.endswith(".json")
             and "_preds" not in f
             and f != f"{OUT_TAG}_summary.json"]   # 排除汇总文件本身，否则会 KeyError
    if not files:
        print("\n没有找到结果文件。")
        return
    agg = {}
    rows = []
    for fname in sorted(files):
        with open(os.path.join(OUT_DIR, fname), encoding="utf-8") as f:
            r = json.load(f)
        agg.setdefault(r["config"], []).append(r)
        rows.append([r["config"], r["seed"], round(r["test_accuracy"], 4), round(r["test_macro_f1"], 4)])

    print("\n" + "=" * 78)
    print(f"{'config':<18}{'seeds':<8}{'accuracy (mean±SD)':<24}{'macro-F1 (mean±SD)':<24}")
    print("-" * 78)
    summary_rows = []
    for config, runs in agg.items():
        acc = np.array([r["test_accuracy"] for r in runs])
        f1 = np.array([r["test_macro_f1"] for r in runs])
        print(f"{config:<18}{len(runs):<8}{acc.mean():.4f} ± {acc.std():.4f}          "
              f"{f1.mean():.4f} ± {f1.std():.4f}")
        summary_rows.append({
            "config": config, "n_seeds": len(runs),
            "accuracy_mean": float(acc.mean()), "accuracy_std": float(acc.std()),
            "macro_f1_mean": float(f1.mean()), "macro_f1_std": float(f1.std()),
        })
    print("=" * 78)

    with open(os.path.join(OUT_DIR, f"{OUT_TAG}_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"protocol": OUT_TAG, "split_dir": SPLIT_DIR, "summary": summary_rows,
                   "per_run": rows}, f, ensure_ascii=False, indent=2)
    print(f"汇总已保存: {os.path.join(OUT_DIR, OUT_TAG + '_summary.json')}")


def main():
    global SPLIT_DIR, OUT_TAG, EPOCHS

    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+",
                        default=["baseline", "single_bal", "single_bal_320", "hierarchical"])
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--split-dir", default=SPLIT_DIR)
    parser.add_argument("--tag", default=OUT_TAG, help="输出文件前缀，如 siteclean / leaky")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--smoke", action="store_true", help="每类只取少量图，1 epoch，不产出正式结果")
    parser.add_argument("--summary-only", action="store_true",
                        help="只根据已有结果文件重新生成汇总，不训练")
    parser.add_argument("--skip-existing", action="store_true",
                        help="跳过已有结果 json 的 配置/种子 组合，只补跑缺失的")
    args = parser.parse_args()

    SPLIT_DIR = args.split_dir
    OUT_TAG = args.tag
    EPOCHS = args.epochs

    print(f"设备: {DEVICE} | 数据: {SPLIT_DIR} | 输出前缀: {OUT_TAG} | epochs={EPOCHS}")

    if args.summary_only:
        summarize()
        return

    entries_train, catids = list_class_files("train")
    entries_val, _ = list_class_files("val")
    entries_test, _ = list_class_files("test")
    print(f"类别顺序: {catids}")
    print(f"train={len(entries_train)}  val={len(entries_val)}  test={len(entries_test)}")

    if args.smoke:
        # 每类抽样，快速验证代码路径能跑通
        def sample(entries, k=16):
            out, seen = [], {}
            for p, c in entries:
                seen[c] = seen.get(c, 0) + 1
                if seen[c] <= k:
                    out.append((p, c))
            return out
        entries_train = sample(entries_train)
        entries_val = sample(entries_val, 4)
        entries_test = sample(entries_test, 8)
        EPOCHS = 1
        OUT_TAG = "smoke"
        print(f"[smoke] train={len(entries_train)} val={len(entries_val)} test={len(entries_test)}")
    else:
        os.makedirs(OUT_DIR, exist_ok=True)

    for config in args.configs:
        for seed in args.seeds:
            if args.skip_existing:
                exists = os.path.join(OUT_DIR, f"{OUT_TAG}_{config}_seed{seed}.json")
                if os.path.exists(exists):
                    print(f"[skip] {config} / seed{seed} 已完成，跳过")
                    continue
            print("\n" + "=" * 66)
            print(f">>> 配置 {config} / 种子 {seed}")
            print("=" * 66)
            result = run_config(config, seed, entries_train, entries_val, entries_test, catids)
            print(f"    完成: accuracy={result['test_accuracy']:.4f} "
                  f"macro_f1={result['test_macro_f1']:.4f} "
                  f"({result['train_seconds']}s)")

    if not args.smoke:
        summarize()


if __name__ == "__main__":
    main()
