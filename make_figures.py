"""
根据 p0/p1 的结果文件生成论文用图。

输出的图（同时存 PNG 300dpi 和 PDF 矢量）：
  fig1_leakage_2x2      泄漏 / 位点 × 基线 / 层级 的 2x2 对比
  fig2_sites_vs_drop    每类点位数 vs 去泄漏后的 F1 落差（核心诊断图）
  fig3_ablation_ladder  四配置消融阶梯
  fig4_cascade_perclass 单阶段 320 vs 层级级联 的逐类对照（哑铃图）
  fig5_confusion        单阶段 320 与层级级联的归一化混淆矩阵
  fig6_loso_sites       亚洲象留一位点交叉验证的逐点位召回

用法：python make_figures.py
"""

import os
import io
import json
import glob

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

OUT_DIR = "figures"
RES_DIR = "p0_results"
P1_DIR = "p1_results"

# 色盲友好配色
BLUE, ORANGE, GREEN, VERM, PURPLE, SKY = (
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9")

CLASS_ORDER = ["24", "90", "154", "149", "100", "127", "128", "119"]
CLASS_LABEL = {
    "24": "Jaguar", "90": "African elephant", "154": "Tiger", "149": "Asian elephant",
    "100": "Lion", "127": "Beisa oryx", "128": "Gerenuk", "119": "Thomson's gazelle",
}
CLASS_SHORT = {
    "24": "Jaguar", "90": "Afr. elephant", "154": "Tiger", "149": "Asian elephant",
    "100": "Lion", "127": "Oryx", "128": "Gerenuk", "119": "Gazelle",
}
N_SITES = {"24": 189, "90": 138, "154": 36, "149": 11,
           "127": 49, "128": 21, "100": 42, "119": 18}

CONFIG_LABEL = {
    "baseline": "Baseline\n(no rebalancing, 224px)",
    "single_bal": "Single-stage\n+ class balancing (224px)",
    "single_bal_320": "Single-stage\n+ balancing (320px)",
    "hierarchical": "Two-stage cascade\n(balancing, 224+320px)",
}
CONFIG_SHORT = {
    "baseline": "Baseline (224px)",
    "single_bal": "+ balancing (224px)",
    "single_bal_320": "+ balancing (320px)",
    "hierarchical": "Two-stage cascade",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.frameon": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


# ---------------------------------------------------------------- 数据读取
def load_runs(tag, config):
    runs = []
    for f in sorted(glob.glob(os.path.join(RES_DIR, f"{tag}_{config}_seed*.json"))):
        if "_preds" in f:
            continue
        with io.open(f, encoding="utf-8") as fh:
            runs.append(json.load(fh))
    return runs


def mean_std(runs, key="test_macro_f1"):
    v = np.array([r[key] for r in runs], dtype=float)
    return v.mean(), v.std(), v


def per_class_mean(runs, catid):
    v = np.array([r["per_class"][catid]["f1-score"] for r in runs], dtype=float)
    return v.mean(), v.std()


def save(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"{name}.{ext}"))
    plt.close(fig)
    print(f"  saved {name}.png / .pdf")


# ---------------------------------------------------------------- Fig 1
def fig1_leakage():
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    models = ["baseline", "hierarchical"]
    x = np.arange(len(models))
    w = 0.36

    leaky_m, site_m = [], []
    leaky_e, site_e = [], []
    for m in models:
        a, b, _ = mean_std(load_runs("leaky", m))
        c, d, _ = mean_std(load_runs("siteclean", m))
        leaky_m.append(a); leaky_e.append(b)
        site_m.append(c); site_e.append(d)

    ax.bar(x - w / 2, leaky_m, w, yerr=leaky_e, capsize=3,
           color=VERM, label="Image-level split (location leakage)", error_kw={"lw": 0.8})
    ax.bar(x + w / 2, site_m, w, yerr=site_e, capsize=3,
           color=BLUE, label="Site-level split (leakage-free)", error_kw={"lw": 0.8})

    for i, m in enumerate(models):
        ax.annotate(f"{leaky_m[i]:.3f}", (x[i] - w / 2, leaky_m[i] + leaky_e[i]), ha="center",
                    va="bottom", fontsize=8, xytext=(0, 4), textcoords="offset points")
        ax.annotate(f"{site_m[i]:.3f}", (x[i] + w / 2, site_m[i] + site_e[i]), ha="center",
                    va="bottom", fontsize=8, xytext=(0, 4), textcoords="offset points")
        ax.annotate(f"Δ {site_m[i] - leaky_m[i]:+.3f}",
                    (x[i], 0.06), ha="center", fontsize=8.5, color="white", weight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(["Baseline (ResNet-18, CE)", "Two-stage cascade (proposed)"])
    ax.set_ylabel("Macro-F1 (mean ± SD, 3 seeds)")
    ax.set_ylim(0, 1.30)
    ax.set_title("Location leakage inflates macro-F1 by ~21 points")
    ax.legend(loc="upper right", fontsize=7.5)
    save(fig, "fig1_leakage_2x2")


# ---------------------------------------------------------------- Fig 2
def fig2_sites_vs_drop():
    """逐类泄漏代价。用排序条形图而非散点，避免 8 个标签互相压叠。"""
    lb = load_runs("leaky", "baseline")
    sb = load_runs("siteclean", "baseline")

    rows = []
    for c in CLASS_ORDER:
        a, _ = per_class_mean(lb, c)
        b, _ = per_class_mean(sb, c)
        rows.append((c, N_SITES[c], b - a))
    rows.sort(key=lambda r: -r[1])          # 按点位数从多到少

    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    y = np.arange(len(rows))
    vals = [r[2] for r in rows]
    # 落差越大的用越深的颜色（按 |Δ| 映射）
    mag = np.abs(np.array(vals))
    norm = (mag - mag.min()) / (mag.max() - mag.min() + 1e-9)
    colors = [plt.cm.Blues(0.30 + 0.60 * v) for v in norm]

    ax.barh(y, vals, color=colors, height=0.66, edgecolor="white", linewidth=0.6)
    for i, (c, n, v) in enumerate(rows):
        ax.annotate(f"{v:+.3f}", (v, i), va="center",
                    ha="right" if v < 0 else "left", fontsize=7.5,
                    xytext=(-4 if v < 0 else 4, 0), textcoords="offset points")

    ax.set_yticks(y)
    ax.set_yticklabels([f"{CLASS_SHORT[c]}  ({n} sites)" for c, n, _ in rows], fontsize=8)
    ax.axvline(0, color="0.35", lw=0.9)
    ax.set_xlabel("Δ macro-F1 when switching to a site-level split")
    ax.set_xlim(-0.55, 0.06)
    ax.set_title("Cost of removing location leakage, by class")
    ax.grid(axis="x", ls=":", lw=0.6, color="0.88")
    ax.set_axisbelow(True)

    from scipy.stats import spearmanr
    rho, p = spearmanr([r[1] for r in rows], vals)
    ax.text(0.5, -0.30,
            f"Spearman ρ = {rho:.2f}, p = {p:.2f} (n = 8); Asian elephant is the outlier",
            transform=ax.transAxes, ha="center", va="top", fontsize=7, color="0.35")
    save(fig, "fig2_sites_vs_drop")
    print(f"    Spearman rho={rho:.3f}, p={p:.4f}")


# ---------------------------------------------------------------- Fig 3
def fig3_ablation():
    configs = ["hierarchical", "baseline", "single_bal", "single_bal_320"]
    vals, errs, labels = [], [], []
    for c in configs:
        m, s, _ = mean_std(load_runs("siteclean", c))
        vals.append(m); errs.append(s); labels.append(CONFIG_SHORT[c])

    base_mean, _, _ = mean_std(load_runs("siteclean", "baseline"))

    fig, ax = plt.subplots(figsize=(5.0, 2.7))
    y = np.arange(len(configs))
    colors = [VERM if c == "hierarchical" else (BLUE if c == "single_bal_320" else "0.62")
              for c in configs]

    ax.barh(y, vals, xerr=errs, capsize=3, color=colors, height=0.6,
            error_kw={"lw": 0.8})
    for i, v in enumerate(vals):
        ax.annotate(f"{v:.3f}  ({v - base_mean:+.3f})", (v + errs[i], y[i]),
                    va="center", ha="left", fontsize=8,
                    xytext=(6, 0), textcoords="offset points")

    ax.axvline(base_mean, color="0.4", lw=0.8, ls="--", zorder=0)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 0.90)
    ax.set_xlabel("Macro-F1 on site-level split (mean ± SD, 3 seeds)")
    ax.set_title("What actually helps: resolution, not cascade architecture")
    ax.grid(axis="x", ls=":", lw=0.6, color="0.85")
    ax.set_axisbelow(True)
    save(fig, "fig3_ablation_ladder")


# ---------------------------------------------------------------- Fig 4
def fig4_cascade_perclass():
    A = load_runs("siteclean", "single_bal_320")
    H = load_runs("siteclean", "hierarchical")

    rows = []
    for c in CLASS_ORDER:
        a, ae = per_class_mean(A, c)
        h, he = per_class_mean(H, c)
        rows.append((c, a, ae, h, he))
    rows.sort(key=lambda r: r[3])

    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    y = np.arange(len(rows))
    for i, (c, a, ae, h, he) in enumerate(rows):
        ax.plot([a, h], [i, i], color="0.75", lw=1.4, zorder=1)
        ax.scatter([a], [i], s=52, color=BLUE, zorder=3, edgecolor="white", linewidth=0.8)
        ax.scatter([h], [i], s=52, color=VERM, zorder=3, edgecolor="white", linewidth=0.8)
        ax.annotate(f"{h - a:+.3f}", ((a + h) / 2, i), fontsize=7.5, color="0.3",
                    ha="center", va="bottom", xytext=(0, 3), textcoords="offset points")

    ax.set_yticks(y)
    ax.set_yticklabels([CLASS_SHORT[c] for c, *_ in rows])
    ax.set_xlabel("Per-class F1 (site-level split, mean of 3 seeds)")
    ax.set_xlim(0.15, 1.02)
    ax.set_title("The cascade hurts exactly the rare, site-poor classes")
    ax.grid(axis="x", ls=":", lw=0.6, color="0.85")
    ax.set_axisbelow(True)
    ax.legend(handles=[Patch(color=BLUE, label="Single-stage + balancing (320px)"),
                       Patch(color=VERM, label="Two-stage cascade")],
              loc="lower right", fontsize=7.5)
    save(fig, "fig4_cascade_perclass")


# ---------------------------------------------------------------- Fig 5
def fig5_confusion():
    """混淆矩阵。注意：类别索引顺序必须从 npz 里的 catids 读取，
    它是 p0_experiments.py 用 sorted(os.listdir()) 生成的
    ['100','119','127','128','149','154','24','90']，
    与 CLASS_ORDER（用于排版的顺序）并不相同，硬编码会导致行列标签错位。"""

    def cm_for(config):
        cm, catids = None, None
        for f in sorted(glob.glob(os.path.join(RES_DIR, f"siteclean_{config}_seed*_preds.npz"))):
            d = np.load(f, allow_pickle=True)
            this_catids = [str(x) for x in d["catids"]]
            if catids is None:
                catids = this_catids
                cm = np.zeros((len(catids), len(catids)), dtype=float)
            assert this_catids == catids, f"catids 顺序不一致: {f}"
            for p, l in zip(d["preds"], d["labels"]):
                cm[l, p] += 1
        cm = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
        return cm, catids

    cmA, catids = cm_for("single_bal_320")
    cmB, catids_b = cm_for("hierarchical")
    assert catids == catids_b
    n = len(catids)
    tick_labels = [CLASS_SHORT[c] for c in catids]

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6))
    for ax, cm, t in zip(axes, [cmA, cmB], ["Single-stage + balancing (320px)", "Two-stage cascade"]):
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(n)); ax.set_yticks(range(n))
        ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=7)
        ax.set_yticklabels(tick_labels, fontsize=7)
        ax.set_title(t, fontsize=9)
        ax.set_xlabel("Predicted", fontsize=8)
        for i in range(n):
            for j in range(n):
                if cm[i, j] >= 0.01:
                    ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6,
                            color="white" if cm[i, j] > 0.5 else "0.15")
    axes[0].set_ylabel("True", fontsize=8)
    fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02, label="Row-normalised fraction")
    save(fig, "fig5_confusion")


# ---------------------------------------------------------------- Fig 6
def fig6_loso():
    with io.open(os.path.join(P1_DIR, "loso_asian_elephant.json"), encoding="utf-8") as f:
        d = json.load(f)
    folds = sorted(d["folds"], key=lambda x: -x["n_test_asian"])
    sites = [f["held_out_site"] for f in folds]
    rec = np.array([f["asian_recall"] for f in folds])
    ns = np.array([f["n_test_asian"] for f in folds])

    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    x = np.arange(len(sites))
    ax.bar(x, rec, color=[VERM if r < 0.9 else BLUE for r in rec], width=0.68)
    ax.axhline(d["asian_recall_mean"], color="0.35", lw=0.9, ls="--",
               label=f"mean = {d['asian_recall_mean']:.3f} ± {d['asian_recall_std']:.3f}")
    for i, (r, k) in enumerate(zip(rec, ns)):
        ax.annotate(f"n={k}", (i, 0.02), ha="center", fontsize=6.5, color="white")
    ax.set_xticks(x)
    ax.set_xticklabels(sites, fontsize=7, rotation=45, ha="right")
    ax.set_ylabel("Asian-elephant recall")
    ax.set_ylim(0, 1.18)
    ax.set_xlabel("Held-out camera site (leave-one-site-out)")
    ax.set_title("Binary elephant sub-task generalises across sites")
    ax.text(len(sites) / 2 - 0.5, 1.06,
            f"mean = {d['asian_recall_mean']:.3f} ± {d['asian_recall_std']:.3f}",
            ha="center", va="bottom", fontsize=7.5, color="0.35")
    save(fig, "fig6_loso_sites")


def main():
    print("生成图表...")
    fig1_leakage()
    fig2_sites_vs_drop()
    fig3_ablation()
    fig4_cascade_perclass()
    fig5_confusion()
    fig6_loso()
    print(f"\n全部完成，输出目录: {os.path.abspath(OUT_DIR)}")


if __name__ == "__main__":
    main()
