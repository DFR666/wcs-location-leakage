"""
按相机点位（site）为**全部 8 个类别**重新划分 train/val/test。

背景：原 create_elephant_site_split.py 只处理了亚洲象/非洲象两个类，其余 6 类仍是
按图像随机划分，因此论文中 "site-independent / leakage-free" 的表述对这 6 类不成立。
本脚本对每一类独立做点位级划分，保证 train/val/test 的点位互不重叠。

文件名格式：animals_XXXX_YYYY.jpg，其中 XXXX = 相机点位编号，YYYY = 点位内序号。
（已实测 8 类共 25,941 张图 100% 匹配该格式）

划分策略：贪心分配（按图像数量从大到小），把每个点位作为一个不可分割的整体分配给
当前"已分配量/目标量"最小的 split，使最终图像量尽量接近 70/10/20，然后做两步校正：
  1) 若总点位数 >= 6 而 test 只有 1 个点位，则从 train 挪最小的点位到 test；
  2) 若 val 图像少于全类 5%，则从 train 挪最小的点位到 val。
输出采用**硬链接**（同一卷 NTFS，几乎不占额外空间），失败时回退为复制。

用法：
    python create_allclass_site_split.py              # 实际执行
    python create_allclass_site_split.py --dry-run    # 只统计不写文件
    python create_allclass_site_split.py --copy       # 用复制代替硬链接
"""

import os
import re
import csv
import shutil
import argparse
from collections import defaultdict

SOURCE_DIR = "images"                       # 原始下载、未经划分的数据
OUTPUT_DIR = "allclass_site_split"          # 输出根目录
STATS_CSV = "allclass_site_stats.csv"       # 每类每 split 的统计
ASSIGN_CSV = "site_assignment.csv"          # 点位 -> split 的完整分配表（可作附件）

SITE_PATTERN = re.compile(r"animals_(\d+)_\d+")
TARGET_RATIOS = {"train": 0.7, "val": 0.1, "test": 0.2}
SPLIT_ORDER = ["train", "val", "test"]

VALID_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".ppm", ".bmp",
                          ".pgm", ".tif", ".tiff", ".webp")

SPECIES = {
    "100": "lion",
    "119": "thomsons_gazelle",
    "127": "beisa_oryx",
    "128": "gerenuk",
    "149": "asian_elephant",
    "154": "tiger",
    "24": "jaguar",
    "90": "african_elephant",
}


def extract_site_id(filename):
    """从 animals_0035_1787.jpg 中取出点位编号 '0035'；不匹配返回 None。"""
    match = SITE_PATTERN.match(filename)
    return match.group(1) if match else None


def group_by_site(catid):
    """返回 {site_id: [filename, ...]}，以及两类被跳过的文件。"""
    folder = os.path.join(SOURCE_DIR, catid)
    site_to_files = defaultdict(list)
    unmatched = []        # 扩展名对，但文件名不是 animals_XXXX_YYYY
    skipped_non_image = []  # 扩展名不对（隐藏文件、元数据等）
    for fname in os.listdir(folder):
        if not fname.lower().endswith(VALID_IMAGE_EXTENSIONS):
            skipped_non_image.append(fname)
            continue
        site_id = extract_site_id(fname)
        if site_id is None:
            unmatched.append(fname)
            continue
        site_to_files[site_id].append(fname)
    return site_to_files, unmatched, skipped_non_image


def greedy_assign(site_to_files):
    """把整个点位分配给当前填充率最低的 split。返回 {split: [site_id, ...]}。"""
    total = sum(len(v) for v in site_to_files.values())
    # 先按图像数降序，同尺寸时按点位编号升序，保证完全可复现
    ordered = sorted(site_to_files.items(), key=lambda kv: (-len(kv[1]), kv[0]))

    counts = {s: 0 for s in SPLIT_ORDER}
    assignment = {s: [] for s in SPLIT_ORDER}

    for site_id, files in ordered:
        def fill_ratio(split_name):
            target = TARGET_RATIOS[split_name] * total
            return counts[split_name] / target if target > 0 else float("inf")

        chosen = min(SPLIT_ORDER, key=fill_ratio)
        counts[chosen] += len(files)
        assignment[chosen].append(site_id)

    return assignment, counts, total


def enforce_min_sites(assignment, counts, total, min_test_sites=2, min_val_ratio=0.05):
    """校正：保证 test 至少 min_test_sites 个点位、val 图像占比不低于 min_val_ratio。"""
    moved = []

    def move(src, dst, site_id):
        assignment[src].remove(site_id)
        assignment[dst].append(site_id)
        n = site_to_sizes[site_id]
        counts[src] -= n
        counts[dst] += n
        moved.append((site_id, src, dst, n))

    # 1) test 点位数不足
    while (len(assignment["test"]) < min_test_sites
           and len(assignment["train"]) > min_test_sites):
        # 从 train 里挪最小的点位过去
        smallest = min(assignment["train"], key=lambda s: (site_to_sizes[s], s))
        move("train", "test", smallest)

    # 2) val 图像太少
    while (counts["val"] < min_val_ratio * total
           and len(assignment["train"]) > min_test_sites):
        smallest = min(assignment["train"], key=lambda s: (site_to_sizes[s], s))
        move("train", "val", smallest)

    return assignment, counts, moved


def materialize(catid, assignment, site_to_files, use_copy):
    """把分好点位的文件写入 OUTPUT_DIR/<split>/<catid>/，默认用硬链接。"""
    n_linked, n_copied, n_skipped = 0, 0, 0
    for split_name in SPLIT_ORDER:
        dst_dir = os.path.join(OUTPUT_DIR, split_name, catid)
        os.makedirs(dst_dir, exist_ok=True)
        for site_id in assignment[split_name]:
            for fname in site_to_files[site_id]:
                src = os.path.join(SOURCE_DIR, catid, fname)
                dst = os.path.join(dst_dir, fname)
                if os.path.exists(dst):
                    n_skipped += 1
                    continue
                if use_copy:
                    shutil.copy2(src, dst)
                    n_copied += 1
                else:
                    try:
                        os.link(src, dst)      # 硬链接：不占额外空间
                        n_linked += 1
                    except OSError:
                        shutil.copy2(src, dst)  # 跨卷或权限问题时回退
                        n_copied += 1
    return n_linked, n_copied, n_skipped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="只统计，不写文件")
    parser.add_argument("--copy", action="store_true", help="用复制代替硬链接")
    args = parser.parse_args()

    global site_to_sizes

    catids = sorted(os.listdir(SOURCE_DIR))
    stats_rows = []
    assign_rows = []
    summary = []

    print(f"{'cat':<6}{'species':<20}{'total':>7}{'sites':>7} | "
          f"{'train(img/site)':>16}{'val(img/site)':>16}{'test(img/site)':>16}")
    print("-" * 100)

    for catid in catids:
        site_to_files, unmatched, skipped_non_image = group_by_site(catid)
        site_to_sizes = {s: len(f) for s, f in site_to_files.items()}
        total = sum(site_to_sizes.values())
        n_sites_total = len(site_to_sizes)

        assignment, counts, total = greedy_assign(site_to_files)
        assignment, counts, moved = enforce_min_sites(assignment, counts, total)

        # 硬性检查：点位不得跨 split 重复
        all_assigned = [s for sp in SPLIT_ORDER for s in assignment[sp]]
        assert len(all_assigned) == len(set(all_assigned)) == n_sites_total, \
            f"类别 {catid} 点位分配有重复或遗漏！"
        assert sum(len(site_to_files[s]) for sp in SPLIT_ORDER for s in assignment[sp]) == total

        if skipped_non_image:
            print(f"  [skip] {catid}: {len(skipped_non_image)} non-image file(s) ignored "
                  f"(e.g. {skipped_non_image[:3]})")
        if unmatched:
            print(f"  [WARN] {catid}: {len(unmatched)} file(s) do not match animals_XXXX_YYYY "
                  f"(e.g. {unmatched[:2]})")
        if moved:
            print(f"  [fix] {catid}: reassigned {moved}")

        print(f"{catid:<6}{SPECIES.get(catid, '?'):<20}{total:>7}{n_sites_total:>7} | "
              f"{counts['train']:>8}/{len(assignment['train']):<7}"
              f"{counts['val']:>8}/{len(assignment['val']):<7}"
              f"{counts['test']:>8}/{len(assignment['test']):<7}")

        # 记录统计
        for split_name in SPLIT_ORDER:
            stats_rows.append({
                "category_id": catid,
                "species": SPECIES.get(catid, ""),
                "split": split_name,
                "n_images": counts[split_name],
                "n_sites": len(assignment[split_name]),
            })
            for site_id in assignment[split_name]:
                assign_rows.append({
                    "category_id": catid,
                    "species": SPECIES.get(catid, ""),
                    "site_id": site_id,
                    "split": split_name,
                    "n_images": site_to_sizes[site_id],
                })

        summary.append((catid, counts, assignment, total))

        if not args.dry_run:
            linked, copied, skipped = materialize(catid, assignment, site_to_files, args.copy)
            if linked or copied:
                print(f"       -> hardlinked {linked}, copied {copied}, skipped existing {skipped}")

    # 汇总
    print("\n" + "=" * 100)
    print("SUMMARY - test-set size per class (reviewers will look at this column)")
    print(f"{'cat':<6}{'species':<20}{'test imgs':>10}{'test sites':>12}   {'warning':<24}")
    print("-" * 100)
    for catid, counts, assignment, total in summary:
        warn = ""
        if len(assignment["test"]) < 2:
            warn = "only 1 test site"
        elif counts["test"] < 50:
            warn = "test set < 50 images"
        if counts["val"] < 20:
            warn = (warn + " / " if warn else "") + "val < 20 images"
        print(f"{catid:<6}{SPECIES.get(catid, '?'):<20}{counts['test']:>10}"
              f"{len(assignment['test']):>12}   {warn:<24}")

    if args.dry_run:
        print("\n[dry-run] nothing written to disk.")
        return

    with open(STATS_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["category_id", "species", "split", "n_images", "n_sites"])
        writer.writeheader()
        writer.writerows(stats_rows)

    with open(ASSIGN_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["category_id", "species", "site_id", "split", "n_images"])
        writer.writeheader()
        writer.writerows(assign_rows)

    print(f"\nDone. split dir: {OUTPUT_DIR}/")
    print(f"stats: {STATS_CSV}   site assignment: {ASSIGN_CSV} (usable as supplementary material)")


if __name__ == "__main__":
    main()
