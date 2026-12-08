"""
macro_volatility_baseline.py — 检验「macro 的波动是否主要出现在基线模型上」

审稿人 4-2 提到 "instability in low-frequency classes"。我们此前只测了本方方法，
本脚本对**基线模型（ACRNN）**做同样的重采样分析，看它的 macro 是否远比自身 micro
以及远比本方法的 macro 更不稳定。

输入：
  /tmp/acrcnn_probs.npy       ACRCNN 在 201 篇测试集上的 sigmoid 概率 (201 × 679)
  /tmp/acrcnn_targets.npy     对应的真值二值矩阵
  /tmp/acrcnn_classes.json    列名（technique id）
  results/predictions/pred_flash_1002.jsonl  本方法的逐篇预测

输出：控制台表格
"""
import json
import numpy as np
from collections import defaultdict

THRESHOLDS = [0.05, 0.10, 0.20, 0.30, 0.50]
N_BOOT = 300
SEED = 42


def par(t):
    return t.split(".")[0] if "." in t else t


def one_to_one(pred, gt):
    pred = list(dict.fromkeys(pred)); gt = list(dict.fromkeys(gt))
    used, pairs = set(), []
    for x in pred:
        if x in gt and x not in used:
            pairs.append((x, x)); used.add(x)
    m = {a for a, _ in pairs}
    for x in pred:
        if x in m:
            continue
        for y in gt:
            if y in used:
                continue
            if par(x) == y or x == par(y):
                pairs.append((x, y)); used.add(y); break
    return pairs


def ours_metrics(sub, present_classes):
    """本方法的 micro / macro（层级感知匹配，macro 仅统计出现过的类）"""
    TP = FP = FN = 0
    tp = defaultdict(int); fp = defaultdict(int); fn = defaultdict(int); sup = defaultdict(int)
    for r in sub:
        prs = one_to_one(r["stage3"], r["gt"])
        mp = {a for a, _ in prs}; mg = {b for _, b in prs}
        TP += len(prs); FP += len(set(r["stage3"])) - len(mp); FN += len(set(r["gt"])) - len(mg)
        for x, y in prs:
            tp[y] += 1
        for x in set(r["stage3"]) - mp:
            fp[x] += 1
        for y in set(r["gt"]) - mg:
            fn[y] += 1
        for y in set(r["gt"]):
            sup[y] += 1
    P = TP / (TP + FP) if TP + FP else 0.0
    R = TP / (TP + FN) if TP + FN else 0.0
    mi = 2 * P * R / (P + R) if P + R else 0.0
    f = [2 * tp[c] / (2 * tp[c] + fp[c] + fn[c])
         for c in sup if (2 * tp[c] + fp[c] + fn[c]) > 0]
    ma = float(np.mean(f)) if f else 0.0
    return mi * 100, ma * 100


def bin_metrics(P, T, idx, thr):
    """ACRNN 的二值化 micro / macro（macro 仅统计该子样本中出现过的类）"""
    B = (P[idx] > thr).astype(int)
    Tt = T[idx]
    tp = (B * Tt).sum(axis=0)
    fp = (B * (1 - Tt)).sum(axis=0)
    fn = ((1 - B) * Tt).sum(axis=0)
    TP, FP, FN = tp.sum(), fp.sum(), fn.sum()
    P_ = TP / (TP + FP) if TP + FP else 0.0
    R_ = TP / (TP + FN) if TP + FN else 0.0
    mi = 2 * P_ * R_ / (P_ + R_) if P_ + R_ else 0.0
    present = Tt.sum(axis=0) > 0
    denom = 2 * tp + fp + fn
    f = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), np.nan)[present]
    f = f[~np.isnan(f)]
    ma = float(np.mean(f)) if len(f) else 0.0
    return mi * 100, ma * 100


def main():
    P = np.load("/tmp/acrcnn_probs.npy")
    T = np.load("/tmp/acrcnn_targets.npy")
    n = P.shape[0]
    print(f"ACRNN 概率矩阵: {P.shape}（{n} 篇 × {P.shape[1]} 类）")

    recs_all = [json.loads(l) for l in open("results/predictions/pred_flash_1002.jsonl") if l.strip()]
    fnames = json.load(open("/tmp/acrcnn_fnames.json"))
    by_name = {r["report_id"]: r for r in recs_all}
    ours = [by_name[f] for f in fnames if f in by_name]
    print(f"本方法同批报告: {len(ours)} 篇\n")

    rng = np.random.RandomState(SEED)
    idxs = [rng.randint(0, n, n) for _ in range(N_BOOT)]

    print("=" * 78)
    print("重采样稳定性：同一批 201 篇，B=300 次 bootstrap")
    print("=" * 78)
    print(f"{'模型':<10}{'工作点':<10}{'Micro 均值':>11}{'Micro SD':>10}{'Macro 均值':>11}{'Macro SD':>10}{'Macro/Micro SD':>15}")

    # ---- 本方法 ----
    mis, mas = [], []
    for idx in idxs:
        sub = [ours[i] for i in idx]
        mi, ma = ours_metrics(sub, None)
        mis.append(mi); mas.append(ma)
    print(f"{'Ours':<10}{'—':<10}{np.mean(mis):>11.2f}{np.std(mis):>10.2f}{np.mean(mas):>11.2f}{np.std(mas):>10.2f}{np.std(mas)/np.std(mis):>14.2f}x")

    # ---- ACRNN 各阈值 ----
    for thr in THRESHOLDS:
        mis, mas = [], []
        for idx in idxs:
            mi, ma = bin_metrics(P, T, idx, thr)
            mis.append(mi); mas.append(ma)
        sd_mi, sd_ma = np.std(mis), np.std(mas)
        ratio = sd_ma / sd_mi if sd_mi > 0 else float("nan")
        print(f"{'ACRNN':<10}{f'th={thr:.2f}':<10}{np.mean(mis):>11.2f}{sd_mi:>10.2f}{np.mean(mas):>11.2f}{sd_ma:>10.2f}{ratio:>14.2f}x")


if __name__ == "__main__":
    main()
