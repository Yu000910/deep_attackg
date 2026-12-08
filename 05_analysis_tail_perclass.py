"""
analyze_r3.py — 审稿意见 5-1 三项分析（层级感知口径）

匹配口径与论文 §4.3.6 的 TRAM "Hierarchy-Aware" 完全一致：
    精确优先，其次父子互认（T1059 ↔ T1059.001），贪心一对一。

输出：
    ① 尾类指标（Head/Middle/Tail，组内 micro）
    ② 逐类性能分布（四分位、F1=0 占比、Macro-F1）
    ③ 跨 5 个随机划分的 Micro-F1（mean ± std）

用法：
    python analyze_r3.py m3_preds.jsonl [--json out.json]
"""
import argparse, glob, json, os
from collections import defaultdict
import numpy as np
from sklearn.model_selection import train_test_split


def par(t):
    return t.split(".")[0] if "." in t else t


def one_to_one(pred, gt):
    """层级感知贪心一对一；返回 [(pred, gt)] 匹配对。"""
    pred, gt = list(dict.fromkeys(pred)), list(dict.fromkeys(gt))
    used, pairs = set(), []
    for x in pred:                      # 第一轮：精确
        if x in gt and x not in used:
            pairs.append((x, x)); used.add(x)
    for x in pred:                      # 第二轮：父子
        if x in used:
            continue
        for y in gt:
            if y in used:
                continue
            if par(x) == y or x == par(y):
                pairs.append((x, y)); used.add(y); break
    return pairs


def stats(preds, trues):
    """返回整体 micro 与每类 TP/FP/FN"""
    TP = FP = FN = 0
    tp_c, fp_c, fn_c = defaultdict(int), defaultdict(int), defaultdict(int)
    for p, t in zip(preds, trues):
        pr = one_to_one(p, t)
        matched_gt = {y for _, y in pr}
        matched_pred = {x for x, _ in pr}
        TP += len(pr)
        FP += len(set(p)) - len(matched_pred)
        FN += len(set(t)) - len(matched_gt)
        for x, y in pr:
            tp_c[y] += 1
        for x in set(p) - matched_pred:
            fp_c[x] += 1
        for y in set(t) - matched_gt:
            fn_c[y] += 1
    P = TP / (TP + FP) if TP + FP else 0.0
    R = TP / (TP + FN) if TP + FN else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    return P, R, F, tp_c, fp_c, fn_c, TP, FP, FN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions")
    ap.add_argument("--stage", default="stage3")
    ap.add_argument("--seeds", default="42,7,13,21,2024")
    ap.add_argument("--gt-glob", default="CTI_reports/*_ground_truth.json")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    files = sorted(glob.glob(args.gt_glob))
    names = [os.path.basename(f) for f in files]
    gt = {n: set(json.load(open(f, encoding="utf-8")).get("actual_found_ids") or [])
          for f, n in zip(files, names)}

    recs = {}
    for line in open(args.predictions, encoding="utf-8"):
        line = line.strip()
        if line:
            r = json.loads(line)
            if r.get(args.stage) is not None:
                recs[r["report_id"]] = r[args.stage]

    have = [n for n in names if n in recs]
    print(f"语料 {len(names)} 篇 | 有预测 {len(recs)} 篇 | 参与分析 {len(have)} 篇")
    print("匹配口径：层级感知（精确 + 父子），贪心一对一\n")

    # 全语料类频用于分层
    freq = defaultdict(int)
    for n in names:
        for c in gt[n]:
            freq[c] += 1

    preds = [recs[n] for n in have]
    trues = [gt[n] for n in have]

    # ---------- 整体 ----------
    P, R, F, tp_c, fp_c, fn_c, TP, FP, FN = stats(preds, trues)
    print("=== 整体（全语料，层级感知）===")
    print(f"  Precision={P*100:.2f}%  Recall={R*100:.2f}%  Micro-F1={F*100:.2f}%"
          f"   (TP={TP} FP={FP} FN={FN})")

    # ---------- ② 逐类分布 ----------
    present = sorted({c for t in trues for c in t})
    rows = []
    for c in present:
        tp, fp, fn = tp_c[c], fp_c[c], fn_c[c]
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        rows.append(dict(cls=c, support=sum(1 for t in trues if c in t),
                         f1=(2 * pr * rc / (pr + rc) if pr + rc else 0.0),
                         group="Head" if freq[c] > 50 else ("Tail" if freq[c] < 5 else "Middle")))
    f1s = np.array([r["f1"] for r in rows])
    macro = float(f1s.mean())
    print(f"\n=== ② 逐类 F1 分布（{len(rows)} 个出现类，Macro-F1={macro*100:.2f}%）===")
    print(f"  median={np.median(f1s):.3f}  P25={np.percentile(f1s,25):.3f}  "
          f"P75={np.percentile(f1s,75):.3f}  P90={np.percentile(f1s,90):.3f}")
    zero = int((f1s == 0).sum())
    print(f"  F1=0 的类: {zero} ({zero/len(rows)*100:.1f}%)")

    # ---------- ① 尾类分层 ----------
    print(f"\n=== ① 尾类分层（组内 micro）===")
    print(f"{'组':<12}{'#类':>5}{'#标注':>7}{'Precision':>11}{'Recall':>10}{'F1':>9}")
    grp = {r["cls"]: r["group"] for r in rows}
    groups = {}
    for g in ("Head", "Middle", "Tail"):
        cs = [c for c in present if grp[c] == g]
        css = set(cs)
        tp = sum(tp_c[c] for c in cs); fp = sum(fp_c[c] for c in cs); fn = sum(fn_c[c] for c in cs)
        gp = tp / (tp + fp) if tp + fp else 0.0
        gr = tp / (tp + fn) if tp + fn else 0.0
        gf = 2 * gp * gr / (gp + gr) if gp + gr else 0.0
        nlab = sum(1 for t in trues for c in t if c in css)
        groups[g] = dict(n_classes=len(cs), n_instances=nlab,
                         precision=gp, recall=gr, f1=gf)
        print(f"{g:<12}{len(cs):>5}{nlab:>7}{gp*100:>10.2f}%{gr*100:>9.2f}%{gf*100:>8.2f}%")

    # ---------- ③ 多划分 ----------
    print(f"\n=== ③ 跨随机划分（层级感知 Micro-F1）===")
    idx_all = list(range(len(names)))
    ms = []
    print(f"{'seed':>6}{'#test':>7}{'P':>9}{'R':>9}{'F1':>9}")
    for seed in [int(x) for x in args.seeds.split(",")]:
        _, te = train_test_split(idx_all, test_size=0.2, random_state=seed)
        tn = [names[i] for i in te if names[i] in recs]
        if not tn:
            continue
        p_, r_, f_, *_ = stats([recs[n] for n in tn], [gt[n] for n in tn])
        ms.append((seed, len(tn), p_, r_, f_))
        print(f"{seed:>6}{len(tn):>7}{p_*100:>8.2f}%{r_*100:>8.2f}%{f_*100:>8.2f}%")
    if ms:
        F_ = np.array([m[4] for m in ms])
        print(f"\n  Micro-F1: mean={F_.mean()*100:.2f}%  std={F_.std()*100:.2f}  "
              f"range=[{F_.min()*100:.2f}, {F_.max()*100:.2f}]  极差={(F_.max()-F_.min())*100:.2f} pp")

    if args.json:
        out = dict(n_reports=len(have), overall=dict(P=P, R=R, F1=F, TP=TP, FP=FP, FN=FN),
                   macro_f1=macro,
                   per_class=rows, groups=groups,
                   f1_dist=dict(median=float(np.median(f1s)),
                                p25=float(np.percentile(f1s, 25)),
                                p75=float(np.percentile(f1s, 75)),
                                p90=float(np.percentile(f1s, 90)),
                                zero=zero),
                   multisplit=[dict(seed=s, n=n, P=p, R=r, F1=f) for s, n, p, r, f in ms])
        json.dump(out, open(args.json, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        print(f"\n[JSON] -> {args.json}")


if __name__ == "__main__":
    main()
