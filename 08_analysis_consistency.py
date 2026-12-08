"""
consistency_eval.py — 5-2(d) 逻辑一致性四项检验 + (c) 模型依赖性

用法：
    python consistency_eval.py

依赖已产出的文件：
    m3_preds.jsonl        1002 篇，deepseek-flash（含 201 测试集）
    m3_det.jsonl          50 篇重跑（确定性检验）
    m3_shuf.jsonl         50 篇候选顺序打乱（顺序不变性）
    windows_plain.jsonl   逐窗口候选与选中（公理合规）
    m3_v4pro.jsonl        201 篇 deepseek-v4-pro（模型依赖）
"""
import json, glob, os
import numpy as np
from collections import Counter


def par(t):
    return t.split(".")[0] if "." in t else t


def load(path):
    if not os.path.exists(path):
        return {}
    out = {}
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            r = json.loads(line)
            out[r["report_id"]] = r
    return out


def one_to_one(pred, gt):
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
            if par(x) == y or x == par(y):
                pairs.append((x, y)); used.add(y); break
    return pairs


def micro(recs, keys=None):
    TP = FP = FN = 0
    for r in recs:
        s3 = set(r["stage3"]); gt = set(r["gt"])
        pr = one_to_one(s3, gt)
        mp = {a for a, _ in pr}; mg = {b for _, b in pr}
        TP += len(pr); FP += len(s3 - mp); FN += len(gt - mg)
    P = TP / (TP + FP) if TP + FP else 0
    R = TP / (TP + FN) if TP + FN else 0
    return P, R, (2 * P * R / (P + R) if P + R else 0), TP, FP, FN


def main():
    base = load("results/predictions/pred_flash_1002.jsonl")
    det = load("results/predictions/pred_flash_rerun_50.jsonl")
    shuf = load("results/predictions/pred_flash_shuffled_50.jsonl")
    v4 = load("results/predictions/pred_v4pro_50.jsonl")

    print("=" * 72)
    print("【#4 确定性】同一输入、T=0、重跑 50 篇")
    print("=" * 72)
    if det:
        same = 0; jac = []
        for rid, r in det.items():
            if rid not in base: continue
            a, b = set(base[rid]["stage3"]), set(r["stage3"])
            if a == b: same += 1
            jac.append(len(a & b) / len(a | b) if a | b else 1.0)
        n = len(jac)
        print(f"  逐篇输出完全一致: {same}/{n} ({same/n*100:.1f}%)")
        print(f"  Jaccard 均值: {np.mean(jac):.4f}")
    else:
        print("  (m3_det.jsonl 尚未生成)")

    print("\n" + "=" * 72)
    print("【#5 候选顺序不变性】打乱候选列表顺序，重跑同 50 篇")
    print("=" * 72)
    if shuf and det:
        same = 0; jac = []
        for rid in set(shuf) & set(det):
            a, b = set(det[rid]["stage3"]), set(shuf[rid]["stage3"])
            if a == b: same += 1
            jac.append(len(a & b) / len(a | b) if a | b else 1.0)
        n = len(jac)
        print(f"  逐篇输出完全一致: {same}/{n} ({same/n*100:.1f}%)")
        print(f"  Jaccard 均值: {np.mean(jac):.4f}  中位 {np.median(jac):.4f}  最低 {min(jac):.4f}")
    else:
        print("  (m3_shuf.jsonl 尚未生成)")

    print("\n" + "=" * 72)
    print("【#6 窗口级公理合规】单次调用内，候选含父子对时是否只选其一")
    print("=" * 72)
    if os.path.exists("results/predictions/windows_flash_50.jsonl"):
        wins = [json.loads(l) for l in open("results/predictions/windows_flash_50.jsonl") if l.strip()]
        applicable = 0; both = 0; child_only = 0; parent_only = 0; neither = 0
        for w in wins:
            c = set(w["cands"])
            pairs = [(x, par(x)) for x in c if "." in x and par(x) in c]
            if not pairs:
                continue
            applicable += 1
            s = set(w["sel"])
            sel_both = sel_child = sel_parent = 0
            for ch, pa in pairs:
                if ch in s and pa in s: sel_both += 1
                elif ch in s: sel_child += 1
                elif pa in s: sel_parent += 1
            if sel_both: both += 1
            elif sel_child and not sel_parent: child_only += 1
            elif sel_parent and not sel_child: parent_only += 1
            elif not (sel_child or sel_parent): neither += 1
        print(f"  总调用次数: {len(wins)}；候选含父子对的调用: {applicable}")
        if applicable:
            print(f"  父子同时被选（违反公理）: {both} ({both/applicable*100:.2f}%)")
            print(f"  只选了子类（符合公理）:   {child_only} ({child_only/applicable*100:.1f}%)")
            print(f"  只选了父类:               {parent_only} ({parent_only/applicable*100:.1f}%)")
            print(f"  两者均未选:               {neither} ({neither/applicable*100:.1f}%)")
    else:
        print("  (windows_plain.jsonl 尚未生成)")

    print("\n" + "=" * 72)
    print("【(c) 模型依赖性】deepseek-flash vs deepseek-v4-pro（同一批 201 篇）")
    print("=" * 72)
    if v4:
        common = sorted(set(v4) & set(base))
        f_recs = [base[r] for r in common]
        v_recs = [v4[r] for r in common]
        for name, recs in (("deepseek-flash", f_recs), ("deepseek-v4-pro", v_recs)):
            P, R, F, TP, FP, FN = micro(recs)
            print(f"  {name:<18} P={P*100:6.2f}%  R={R*100:6.2f}%  Micro-F1={F*100:6.2f}%")
        jac = []
        for r in common:
            a, b = set(base[r]["stage3"]), set(v4[r]["stage3"])
            jac.append(len(a & b) / len(a | b) if a | b else 1.0)
        print(f"  逐篇输出 Jaccard: 均值 {np.mean(jac):.3f}")
        print(f"  样本量: {len(common)} 篇")
    else:
        print("  (m3_v4pro.jsonl 尚未生成)")


if __name__ == "__main__":
    main()
