"""
multisplit_eval.py — 多随机划分显著性评估（审稿意见 5-1 第 3 项）

思路：Deep-AttacKG 是 target-domain zero-shot，模型不依赖目标域训练数据，
      因此只要对全部 1,002 篇都跑出预测，就可以在任意 80/20 划分上离线评估，
      无需为每个划分重新推理。

用法：
    python multisplit_eval.py m3_preds.jsonl --stage stage3
    python multisplit_eval.py m3_preds.jsonl --stage stage3 --seeds 42,7,13,21,2024 --json out.json

输出：
    - 每个划分的 Micro/Macro P/R/F1
    - 跨划分 mean ± std
    - 与种子 42（论文所用划分）的差异
"""
import argparse
import glob
import json
import os
import numpy as np
from sklearn.model_selection import train_test_split


def parent(t):
    return t.split(".")[0] if "." in t else t


def one_to_one(pred, gt):
    """层级感知匹配：精确优先，其次父子互认，贪心一对一（与正文口径一致）。"""
    pred = list(dict.fromkeys(pred)); gt = list(dict.fromkeys(gt))
    used, pairs = set(), []
    for x in pred:
        if x in gt and x not in used:
            pairs.append((x, x)); used.add(x)
    for x in pred:
        if x in {a for a, _ in pairs}:
            continue
        for y in gt:
            if y in used:
                continue
            if parent(x) == y or x == parent(y):
                pairs.append((x, y)); used.add(y); break
    return pairs


def micro(preds, trues):
    """层级感知口径的 micro P/R/F1（与论文正文一致）。"""
    TP = FP = FN = 0
    for p, t in zip(preds, trues):
        pr = one_to_one(p, t)
        mp = {a for a, _ in pr}; mg = {b for _, b in pr}
        TP += len(pr); FP += len(set(p)) - len(mp); FN += len(set(t)) - len(mg)
    P = TP / (TP + FP) if TP + FP else 0.0
    R = TP / (TP + FN) if TP + FN else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    return P, R, F, TP, FP, FN


def macro_present(preds, trues):
    """逐类 F1 的平均；每类 TP/FP/FN 同样按层级感知一对一归属。"""
    from collections import defaultdict
    tp, fp, fn = defaultdict(int), defaultdict(int), defaultdict(int)
    present = set()
    for p, t in zip(preds, trues):
        pr = one_to_one(p, t)
        mp = {a for a, _ in pr}; mg = {b for _, b in pr}
        present |= set(t)
        for x, y in pr: tp[y] += 1
        for x in set(p) - mp: fp[x] += 1
        for y in set(t) - mg: fn[y] += 1
    fs = []
    for c in present:
        a, b, d = tp[c], fp[c], fn[c]
        pr = a / (a + b) if a + b else 0.0
        rc = a / (a + d) if a + d else 0.0
        fs.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return float(np.mean(fs)) if fs else 0.0, len(present)


def group_of(freq, head=50, tail=5):
    if freq > head: return "Head"
    if freq < tail: return "Tail"
    return "Middle"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions")
    ap.add_argument("--stage", default="stage3", choices=["stage1", "stage2", "stage3"])
    ap.add_argument("--seeds", default="42,7,13,21,2024")
    ap.add_argument("--gt-glob", default="CTI_reports/*_ground_truth.json")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    seeds = [int(x) for x in args.seeds.split(",")]

    # 与训练脚本一致的报告顺序
    files = sorted(glob.glob(args.gt_glob))
    names = [os.path.basename(f) for f in files]
    gt = {}
    for f, n in zip(files, names):
        gt[n] = set(json.load(open(f, encoding="utf-8")).get("actual_found_ids") or [])

    recs = {}
    for line in open(args.predictions, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if r.get(args.stage) is not None:
            recs[r["report_id"]] = r[args.stage]

    have = [n for n in names if n in recs]
    print(f"语料 {len(names)} 篇 | 已有 {args.stage} 预测 {len(recs)} 篇")
    if len(have) < 0.9 * len(names):
        print(f"  [WARN] 仅 {len(have)}/{len(names)} 篇有预测，多划分结果会偏乐观")

    # 全语料类频（用于分层）
    freq = {}
    for n in names:
        for c in gt[n]:
            freq[c] = freq.get(c, 0) + 1

    idx_all = list(range(len(names)))
    rows = []
    print(f"\n{'seed':>6}{'#test':>7}{'Micro-P':>10}{'Micro-R':>10}{'Micro-F1':>10}"
          f"{'Macro-F1':>10}{'Head':>8}{'Mid':>8}{'Tail':>8}")
    print("-" * 92)
    for seed in seeds:
        _, te = train_test_split(idx_all, test_size=0.2, random_state=seed)
        test_names = [names[i] for i in te if names[i] in recs]
        preds = [recs[n] for n in test_names]
        trues = [gt[n] for n in test_names]
        if not preds:
            print(f"{seed:>6}   (无预测，跳过)")
            continue
        P, R, F, *_ = micro(preds, trues)
        MF, ncls = macro_present(preds, trues)
        # 逐类分层：按该类在**全语料**的频次分组，聚合 TP/FP/FN 后算 micro
        from collections import defaultdict
        agg = defaultdict(lambda: [0, 0, 0])
        for n in test_names:
            sp, st = set(recs[n]), gt[n]
            for c in sp | st:
                g = group_of(freq.get(c, 0))
                a = agg[g]
                if c in sp and c in st: a[0] += 1
                elif c in sp: a[1] += 1
                elif c in st: a[2] += 1
        gres = {}
        for g in ("Head", "Middle", "Tail"):
            a, b, d = agg[g]
            pr = a / (a + b) if a + b else 0.0
            rc = a / (a + d) if a + d else 0.0
            gres[g] = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        rows.append(dict(seed=seed, n=len(preds), P=P, R=R, F1=F, macro=MF,
                         n_classes=ncls, **gres))
        print(f"{seed:>6}{len(preds):>7}{P*100:>9.2f}%{R*100:>9.2f}%{F*100:>9.2f}%"
              f"{MF*100:>9.2f}%{gres['Head']*100:>7.2f}%{gres['Middle']*100:>7.2f}%"
              f"{gres['Tail']*100:>7.2f}%")

    if len(rows) > 1:
        F = np.array([r["F1"] for r in rows])
        MF = np.array([r["macro"] for r in rows])
        print("-" * 92)
        print(f"{'mean':>6}{'':>7}{np.mean([r['P'] for r in rows])*100:>9.2f}%"
              f"{np.mean([r['R'] for r in rows])*100:>9.2f}%{F.mean()*100:>9.2f}%"
              f"{MF.mean()*100:>9.2f}%")
        print(f"{'std':>6}{'':>7}{np.std([r['P'] for r in rows])*100:>9.2f}%"
              f"{np.std([r['R'] for r in rows])*100:>9.2f}%{F.std()*100:>9.2f}%"
              f"{MF.std()*100:>9.2f}%")
        print(f"\nMicro-F1 跨划分: mean={F.mean()*100:.2f}%  std={F.std()*100:.2f}  "
              f"range=[{F.min()*100:.2f}, {F.max()*100:.2f}]  极差={ (F.max()-F.min())*100:.2f} pp")
        base = next((r for r in rows if r["seed"] == 42), rows[0])
        print(f"相对 seed=42 划分: 最大偏离 {max(abs(F-base['F1']))*100:.2f} pp")

    if args.json:
        json.dump(rows, open(args.json, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        print(f"\n[JSON] -> {args.json}")


if __name__ == "__main__":
    main()
