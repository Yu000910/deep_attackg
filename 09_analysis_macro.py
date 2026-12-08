"""
compute_macro_metrics.py — 从逐篇预测（predictions*.jsonl）计算 R3 新增指标。

用途：支撑审稿意见 4-2（Macro-F1）与 5-1（尾类指标 / 每类分布 / 多划分显著性）。

用法：
    python compute_macro_metrics.py predictions_M1M2.jsonl --stage stage2
    python compute_macro_metrics.py predictions_full.jsonl --stage stage3 --json out.json

输出：
    1) Micro / Macro 双口径 P/R/F1（含 95% bootstrap CI）
    2) 每类 P/R/F1 明细（可导出 CSV）
    3) Head / Middle / Tail 分组指标
    4) 每类 F1 分布的若干分位点与退化比例

Macro 两种口径：
    --macro-scope present  ：只在测试集中出现过的类别上取平均（默认，推荐主口径）
    --macro-scope all679   ：在全部 679 类上取平均，未出现类按 F1=0 计（XMC 常见口径）
"""
import argparse
import json
import numpy as np
from collections import defaultdict


# ---------------------------------------------------------------- 基础
def load_records(path):
    recs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


def per_class_stats(preds, trues, classes):
    """返回 {class: (tp, fp, fn)}"""
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)
    for p, t in zip(preds, trues):
        p, t = set(p), set(t)
        for c in p & t:
            tp[c] += 1
        for c in p - t:
            fp[c] += 1
        for c in t - p:
            fn[c] += 1
    out = {}
    for c in classes:
        out[c] = (tp.get(c, 0), fp.get(c, 0), fn.get(c, 0))
    return out


def f1_of(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def micro(preds, trues):
    TP = sum(len(set(p) & set(t)) for p, t in zip(preds, trues))
    FP = sum(len(set(p) - set(t)) for p, t in zip(preds, trues))
    FN = sum(len(set(t) - set(p)) for p, t in zip(preds, trues))
    p = TP / (TP + FP) if TP + FP else 0.0
    r = TP / (TP + FN) if TP + FN else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return dict(precision=p, recall=r, f1=f, tp=TP, fp=FP, fn=FN)


def macro(preds, trues, scope="present", all_classes=None):
    """scope='present': 仅测试集中出现过的类；scope='all679': 全部类，未出现按 0。"""
    present = set()
    for t in trues:
        present.update(t)
    if scope == "present":
        classes = sorted(present)
    else:
        classes = sorted(set(all_classes) | present)
    st = per_class_stats(preds, trues, classes)
    P, R, F = [], [], []
    for c in classes:
        tp, fp, fn = st[c]
        p, r, f = f1_of(tp, fp, fn)
        P.append(p); R.append(r); F.append(f)
    return dict(precision=float(np.mean(P)), recall=float(np.mean(R)),
                f1=float(np.mean(F)), n_classes=len(classes),
                max_possible_recall=(len(present) / len(classes)) if classes else 0.0)


def bootstrap_ci(preds, trues, n_boot=1000, seed=42, scope="present", all_classes=None):
    rng = np.random.RandomState(seed)
    n = len(preds)
    mf, MF = [], []
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        bp = [preds[i] for i in idx]
        bt = [trues[i] for i in idx]
        mf.append(micro(bp, bt)["f1"])
        MF.append(macro(bp, bt, scope, all_classes)["f1"])
    out = {}
    for name, arr in (("micro_f1", mf), ("macro_f1", MF)):
        a = np.sort(arr)
        out[name] = dict(mean=float(a.mean()),
                         lo=float(a[int(0.025 * n_boot)]),
                         hi=float(a[int(0.975 * n_boot)]))
    return out


# ---------------------------------------------------------------- 分组
def corpus_freq(gt_dir_pattern, all_json):
    """CTI-1002 全语料类频，用于 Head/Mid/Tail 分组（与 §3.1.2 口径一致）。"""
    from collections import Counter
    import glob
    cnt = Counter()
    for f in glob.glob(all_json):
        with open(f, encoding="utf-8") as fh:
            cnt.update(set(json.load(fh).get("actual_found_ids") or []))
    return cnt


def group_of(f, head=50, tail=5):
    if f > head:
        return "Head (>50)"
    if f < tail:
        return "Tail (<5)"
    return "Middle (5-50)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions")
    ap.add_argument("--stage", default="stage3", choices=["stage1", "stage2", "stage3"])
    ap.add_argument("--macro-scope", default="present", choices=["present", "all679"])
    ap.add_argument("--gt-glob", default="CTI_reports/*_ground_truth.json")
    ap.add_argument("--json", default="")
    ap.add_argument("--csv", default="")
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()

    recs = load_records(args.predictions)
    recs = [r for r in recs if r.get(args.stage) is not None]
    if not recs:
        raise SystemExit(f"{args.stage} 全为空（M3 未运行？）")
    preds = [r[args.stage] for r in recs]
    trues = [r["gt"] for r in recs]

    freq = corpus_freq(None, args.gt_glob)
    all_classes = sorted(freq.keys())

    mi = micro(preds, trues)
    ma = macro(preds, trues, "present")
    ma_all = macro(preds, trues, "all679", all_classes)
    ci = bootstrap_ci(preds, trues, args.boot, scope="present",
                      all_classes=all_classes)

    print(f"\n{'='*68}")
    print(f"指标汇总 — {args.stage} — {len(recs)} 篇报告")
    print(f"{'='*68}")
    print(f"{'口径':<22}{'Precision':>11}{'Recall':>11}{'F1':>11}")
    print("-"*68)
    print(f"{'Micro':<22}{mi['precision']*100:>10.2f}%{mi['recall']*100:>10.2f}%{mi['f1']*100:>10.2f}%")
    print(f"{'Macro (present)':<22}{ma['precision']*100:>10.2f}%{ma['recall']*100:>10.2f}%{ma['f1']*100:>10.2f}%   n={ma['n_classes']} 类")
    print(f"{'Macro (all 679)':<22}{ma_all['precision']*100:>10.2f}%{ma_all['recall']*100:>10.2f}%{ma_all['f1']*100:>10.2f}%   n={ma_all['n_classes']} 类")
    print("-"*68)
    print(f"95% CI  Micro-F1: [{ci['micro_f1']['lo']*100:.2f}, {ci['micro_f1']['hi']*100:.2f}]"
          f"   宽度 {(ci['micro_f1']['hi']-ci['micro_f1']['lo'])*100:.2f} pp")
    print(f"95% CI  Macro-F1: [{ci['macro_f1']['lo']*100:.2f}, {ci['macro_f1']['hi']*100:.2f}]"
          f"   宽度 {(ci['macro_f1']['hi']-ci['macro_f1']['lo'])*100:.2f} pp")

    # ---- 每类明细 ----
    present = sorted({c for t in trues for c in t})
    st = per_class_stats(preds, trues, present)
    rows = []
    for c in present:
        tp, fp, fn = st[c]
        p, r, f = f1_of(tp, fp, fn)
        sup = sum(1 for t in trues if c in t)
        rows.append(dict(cls=c, support=sup, tp=tp, fp=fp, fn=fn,
                         precision=p, recall=r, f1=f,
                         group=group_of(freq.get(c, 0))))
    f1s = np.array([r["f1"] for r in rows])

    print(f"\n每类 F1 分布（{len(rows)} 个出现类）")
    print(f"  mean {f1s.mean():.3f} | median {np.median(f1s):.3f} | std {f1s.std():.3f}")
    for q in (25, 50, 75, 90):
        print(f"  P{q:<3}= {np.percentile(f1s, q):.3f}", end="")
    print()
    zero = int((f1s == 0).sum())
    print(f"  F1 = 0 的类: {zero} ({zero/len(rows)*100:.1f}%)")
    single = [r for r in rows if r["support"] == 1]
    print(f"  支持数=1 的类: {len(single)} ({len(single)/len(rows)*100:.1f}%)"
          f" | 其中 F1 只能取 0 或 1: F1>0 的 {(sum(1 for r in single if r['f1']>0))} 个")

    # ---- 分组指标 ----
    print(f"\n按类频分组（口径：CTI-1002 全语料出现次数）")
    print(f"{'组':<14}{'#类':>6}{'#标注':>8}{'Precision':>11}{'Recall':>10}{'F1':>9}")
    print("-"*66)
    groups = {}
    for g in ("Head (>50)", "Middle (5-50)", "Tail (<5)"):
        sub = [r for r in rows if r["group"] == g]
        if not sub:
            continue
        nlab = sum(r["support"] for r in sub)
        P = np.mean([r["precision"] for r in sub])
        R = np.mean([r["recall"] for r in sub])
        F = np.mean([r["f1"] for r in sub])
        groups[g] = dict(n_classes=len(sub), n_instances=nlab,
                         precision=float(P), recall=float(R), f1=float(F))
        print(f"{g:<14}{len(sub):>6}{nlab:>8}{P*100:>10.2f}%{R*100:>9.2f}%{F*100:>8.2f}%")

    if args.csv:
        import csv
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\n[CSV] 每类明细 -> {args.csv}")

    if args.json:
        out = dict(
            stage=args.stage, n_reports=len(recs),
            micro=mi, macro_present=ma, macro_all679=ma_all,
            ci=ci, per_class=rows, groups=groups,
            f1_distribution=dict(
                mean=float(f1s.mean()), median=float(np.median(f1s)),
                std=float(f1s.std()),
                p25=float(np.percentile(f1s, 25)),
                p75=float(np.percentile(f1s, 75)),
                zero_f1_classes=zero,
                singleton_classes=len(single),
            ),
        )
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print(f"[JSON] 完整结果 -> {args.json}")


if __name__ == "__main__":
    main()
