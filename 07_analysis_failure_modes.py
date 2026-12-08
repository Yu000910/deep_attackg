"""
failure_analysis.py — 系统性失败模式分析（审稿意见 5-2 (a)）

在不重新推理的前提下，把 M3 的每一个错误归入可解释的类别，并统计其占比。
这比"两个案例研究"强的地方在于：它覆盖全部报告、给出分布。

错误分解：
  假阴性 (FN)：
    - Coverage Failure   : 正确技术在 Stage-1/2 就从未进入候选池（检索瓶颈）
    - Logic Rejection    : 正确技术在候选池中，但被 Stage-3 逻辑门拒绝（误杀）
  假阳性 (FP)：
    - Granularity-Coarse : 预测比真值更粗（预测父类，真值是子类）
    - Granularity-Fine   : 预测比真值更细（预测子类，真值是父类）
    - Sibling Confusion  : 与某真值同父但不同子技术（兄弟混淆）
    - Unrelated          : 与任何真值都无层级关系（幻觉/无关扩展）

用法：
    python failure_analysis.py m3_preds.jsonl [--json out.json]
"""
import argparse
import json
from collections import Counter, defaultdict


def parent(t):
    return t.split(".")[0] if "." in t else t


def is_sub(t):
    return "." in t


def classify_fp(pred, gts):
    """返回该假阳性的类别"""
    if any(is_sub(g) and pred == parent(g) for g in gts):
        return "Granularity-Coarse"
    if any(is_sub(pred) and parent(pred) == g for g in gts):
        return "Granularity-Fine"
    if any(is_sub(pred) and is_sub(g) and parent(pred) == parent(g) for g in gts):
        return "Sibling Confusion"
    return "Unrelated"


def covered(pred_set, truth):
    """层级感知：真值是否被任一预测覆盖"""
    return any(x == truth or parent(x) == truth or x == parent(truth) for x in pred_set)


def classify_fn(gt, stage2):
    """返回该假阴性的类别（层级感知口径）"""
    s2 = set(stage2)
    if gt in s2:
        return "Logic Rejection (exact in pool)"
    if parent(gt) in s2 or any(is_sub(x) and parent(x) == gt for x in s2):
        return "Logic Rejection (hier. in pool)"
    return "Coverage Failure"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    recs = [json.loads(l) for l in open(args.predictions, encoding="utf-8") if l.strip()]
    recs = [r for r in recs if r.get("stage3") is not None]
    print(f"有效报告: {len(recs)} 篇")

    fn_c = Counter(); fp_c = Counter()
    pool_s1 = pool_s2 = pool_s3 = 0
    tp_m2 = tp_m3 = 0
    kept_tp = dropped_tp = filtered_fp = kept_fp = 0

    for r in recs:
        s2 = set(r["stage2"]); s3 = set(r["stage3"]); gt = set(r["gt"])
        pool_s2 += len(s2); pool_s3 += len(s3)
        # 假阴性（以标注标签为基准）
        for g in gt - s3:
            fn_c[classify_fn(g, s2)] += 1
        # 假阳性（以标注标签为基准）
        for p in s3 - gt:
            fp_c[classify_fp(p, gt)] += 1
        # 逻辑门的增量贡献（M2 -> M3），严格口径
        tp_m2 += len(s2 & gt); tp_m3 += len(s3 & gt)
        kept_tp += len(s3 & gt)
        dropped_tp += len((s2 & gt) - s3)
        filtered_fp += len((s2 - gt) - s3)
        kept_fp += len(s3 - gt)

    total_fn = sum(fn_c.values()); total_fp = sum(fp_c.values())
    print(f"\n平均候选池: Stage2 {pool_s2/len(recs):.1f}/篇 → Stage3 {pool_s3/len(recs):.1f}/篇")
    print(f"TP: M2={tp_m2} → M3={tp_m3}  (M3 保留 {kept_tp}, 误杀 {dropped_tp})")
    print(f"FP: M2 候选中的假阳 {filtered_fp + kept_fp}"
          f"  → 逻辑门剔除 {filtered_fp}，残留 {kept_fp}")

    print(f"\n=== 假阴性 (FN={total_fn}) 归因 ===")
    for k, v in fn_c.most_common():
        print(f"  {k:<32} {v:>5}  {v/total_fn*100:>5.1f}%")
    print(f"\n=== 假阳性 (FP={total_fp}) 归因 ===")
    for k, v in fp_c.most_common():
        print(f"  {k:<32} {v:>5}  {v/total_fp*100:>5.1f}%")

    # 逻辑门的两个关键数字（审稿人 5-2 的核心）
    print(f"\n=== 逻辑门的增益与代价 ===")
    tot_fp2 = filtered_fp + kept_fp
    print(f"  正确剔除的假阳: {filtered_fp} / {tot_fp2} = {filtered_fp/tot_fp2*100:.1f}%")
    print(f"  误杀的正确候选: {dropped_tp} / {tp_m2} = "
          f"{dropped_tp/tp_m2*100 if tp_m2 else 0:.1f}%")

    if args.json:
        json.dump(dict(n_reports=len(recs), fn=fn_c, fp=fp_c,
                       pool_s2=pool_s2/len(recs), pool_s3=pool_s3/len(recs),
                       tp_m2=tp_m2, tp_m3=tp_m3, dropped_tp=dropped_tp,
                       filtered_fp=filtered_fp, kept_fp=kept_fp),
                  open(args.json, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        print(f"\n[JSON] -> {args.json}")


if __name__ == "__main__":
    main()
