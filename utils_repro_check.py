"""
repro_check.py — 给定逐篇预测，枚举所有已知匹配/聚合口径，找出最接近论文表 5 的组合。

用法：
    python repro_check.py <predictions.jsonl> [--paper M1:15.40,89.50,26.20] [--stage stage1]

口径维度：
    匹配   : exact（精确） | parent（父-子） | sibling（父-子+兄弟）
    去重   : no_dedup（同一真值可被多个预测重复计 TP，6 月脚本口径） | dedup（一一对应）
    聚合   : micro（全局） | per_report_avg（逐篇 P/R/F1 再平均，1 月脚本口径）
"""
import sys, json, argparse
import numpy as np


def parent(t):
    return t.split(".")[0] if "." in t else t


MATCHERS = {
    "exact": lambda x, y: x == y,
    "parent": lambda x, y: x == y or parent(x) == y or x == parent(y),
    "sibling": lambda x, y: (x == y or parent(x) == y or x == parent(y)
                             or parent(x) == parent(y)),
}


def score(preds, trues, matcher, dedup):
    """返回 (共用的 TP/FP/FN) 以及逐篇明细，供两种聚合使用。"""
    per = []
    for p, t in zip(preds, trues):
        p, t = list(dict.fromkeys(p)), list(dict.fromkeys(t))
        if dedup:
            used, tp = set(), 0
            for x in p:
                for y in t:
                    if y not in used and matcher(x, y):
                        used.add(y); tp += 1; break
            cov = len(used)
        else:
            tp = sum(1 for x in p if any(matcher(x, y) for y in t))
            cov = sum(1 for y in t if any(matcher(x, y) for x in p))
        per.append((tp, cov, len(p), len(t)))
    return per


def aggregate(per, mode):
    if mode == "micro":
        TP = sum(a for a, b, c, d in per)
        FP = sum(c - a for a, b, c, d in per)
        FN = sum(d - b for a, b, c, d in per)
        P = TP / (TP + FP) if TP + FP else 0
        R = TP / (TP + FN) if TP + FN else 0
    else:  # per_report_avg
        ps, rs, fs = [], [], []
        for tp, cov, np_, nt in per:
            # 1 月脚本口径：precision 用 tp/|pred|，recall 用 covered/|true|
            p = tp / np_ if np_ else 0
            r = cov / nt if nt else 0
            ps.append(p); rs.append(r)
            fs.append(2 * p * r / (p + r) if p + r else 0)
        P, R = float(np.mean(ps)), float(np.mean(rs))
        return P * 100, R * 100, float(np.mean(fs)) * 100
    F = 2 * P * R / (P + R) if P + R else 0
    return P * 100, R * 100, F * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions")
    ap.add_argument("--stage", default="stage1")
    ap.add_argument("--target", default="15.40,89.50")
    args = ap.parse_args()

    recs = [json.loads(l) for l in open(args.predictions) if l.strip()]
    recs = [r for r in recs if r.get(args.stage) is not None]
    preds = [r[args.stage] for r in recs]
    trues = [r["gt"] for r in recs]
    tP, tR = [float(x) for x in args.target.split(",")]

    print(f"预测文件: {args.predictions}  阶段: {args.stage}  报告数: {len(recs)}")
    print(f"平均候选: {np.mean([len(p) for p in preds]):.1f} /篇")
    print(f"论文目标: P={tP:.2f}%  R={tR:.2f}%\n")
    print(f"{'匹配':<9}{'去重':<8}{'聚合':<15}{'P':>9}{'R':>9}{'F1':>9}{'距离':>9}")
    print("-" * 70)

    rows = []
    for mname, fn in MATCHERS.items():
        for dedup in (False, True):
            per = score(preds, trues, fn, dedup)
            for mode in ("micro", "per_report_avg"):
                P, R, F = aggregate(per, mode)
                dist = abs(P - tP) + abs(R - tR)
                rows.append((dist, mname, dedup, mode, P, R, F))
    rows.sort()
    for dist, mname, dedup, mode, P, R, F in rows:
        flag = "  ★" if dist < 3 else ""
        print(f"{mname:<9}{('dedup' if dedup else 'no_dedup'):<8}{mode:<15}"
              f"{P:>8.2f}%{R:>8.2f}%{F:>8.2f}%{dist:>9.2f}{flag}")


if __name__ == "__main__":
    main()
