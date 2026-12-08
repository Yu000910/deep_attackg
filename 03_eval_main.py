"""
Deep-AttacKG Main Evaluation Script
Reproduces Table 3 (Main Results) and Table 5 (Ablation Study)
Protocol B: Zero-Shot evaluation on 201 test reports

Key fixes:
- Uses strict exact-match Micro-F1 (standard definition)
- Properly reads published test_split.json
- Saves structured results to evaluation_results.json
- Computes 95% bootstrap confidence intervals
- Fixed random seeds for reproducibility

Usage: python run_main_evaluation.py [--quick] [--compute-fairness]
"""
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
import glob
import argparse
import time
import torch
import numpy as np
from tqdm import tqdm
from openai import OpenAI
from sentence_transformers import SentenceTransformer, util, CrossEncoder
from rank_bm25 import BM25Okapi
import re
import random

# ================= Reproducibility =================
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ================= Configuration =================
BI_ENCODER_PATH = "./cti_model_20k_finetuned"
CROSS_ENCODER_PATH = "./cti_reranker_final"

TECHNIQUE_DIR = "./attack-pattern"
REPORTS_DIR = "./CTI_reports"

LLM_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "your-deepseek-api-key")
LLM_BASE_URL = "https://api.deepseek.com"
client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)

TOP_K_RETRIEVE = 50
TOP_K_RERANK = 10

PROMPT_VARIANT = "v3"
MODEL_NAME = "deepseek-chat"
SHUFFLE_CANDIDATES = False
DUMP_WINDOWS = ""
WINDOW_RECS = []
QUICK_TEST = False
QUICK_N = 5


# ================= 1. Load Models and Knowledge Base =================
def load_system():
    print(">>> Loading Deep-AttacKG System...")
    bi_encoder = SentenceTransformer(BI_ENCODER_PATH)
    cross_encoder = CrossEncoder(CROSS_ENCODER_PATH)

    kb_texts, kb_ids, kb_tokens, kb_info = [], [], [], {}
    json_files = glob.glob(os.path.join(TECHNIQUE_DIR, "*.json"))
    for fpath in json_files:
        try:
            with open(fpath, 'r', encoding='utf-8') as f:
                content = json.load(f)
            for obj in content.get('objects', []):
                if obj.get('type') != 'attack-pattern':
                    continue
                is_ent = any(p.get('kill_chain_name') == 'mitre-attack'
                           for p in obj.get('kill_chain_phases', []))
                if not is_ent or obj.get('x_mitre_deprecated') or obj.get('revoked'):
                    continue
                tech_id = None
                for ref in obj.get('external_references', []):
                    if ref.get('source_name') == 'mitre-attack':
                        tech_id = ref.get('external_id')
                        break
                if not tech_id:
                    continue
                name = obj['name']
                desc = obj.get('description', '')
                text = f"{name}: {desc}"
                kb_ids.append(tech_id)
                kb_texts.append(text)
                kb_tokens.append(f"{name} {desc} {tech_id}".lower().split())
                kb_info[tech_id] = {"name": name, "desc": desc}
        except:
            pass

    print(f"   Loaded {len(kb_texts)} techniques from MITRE ATT&CK KB.")
    kb_embs = bi_encoder.encode(kb_texts, convert_to_tensor=True, show_progress_bar=True)
    bm25 = BM25Okapi(kb_tokens)
    return bi_encoder, cross_encoder, kb_embs, bm25, kb_ids, kb_texts, kb_info


# ================= 2. Sliding Window (3-sentence, stride 1) =================
def get_sliding_windows(text):
    sentences = re.split(r'(?<=[.!?])\s+', text)
    sentences = [s.strip() for s in sentences if len(s) > 10]
    windows = []
    for i in range(0, len(sentences), 1):
        chunk = " ".join(sentences[i : i + 3])
        if len(chunk) > 20:
            windows.append(chunk)
    return windows if windows else [text]


# ================= 3. LLM Constrained Inference (Stage 3) =================
def llm_listwise_select(chunk_text, candidates, kb_info):
    cand_str = ""
    for idx, cid in enumerate(candidates):
        info = kb_info.get(cid, {})
        cand_str += f"Option {idx}: [ID: {cid}] {info.get('name')}\n   Desc: {info.get('desc', '')[:200]}...\n"

    if PROMPT_VARIANT == "v2":       # 原版：两条规则
        prompt = f"""CTI Expert Task: Select ATT&CK techniques that strictly match the text.
Text: \"{chunk_text}\"
Options:
{cand_str}
Rules:
1. Select ONLY if the text describes specific malicious behavior matching the option.
2. If benign/generic, return empty.
Output JSON: {{ "indices": [0, 2] }}"""
    elif PROMPT_VARIANT == "v1":     # 最早：四条指令
        prompt = f"""
You are a Cyber Threat Intelligence Expert.
Your Task: Identify if the text describes any of the listed ATT&CK techniques.

Text: \"{chunk_text}\"

Candidate Options:
{cand_str}

Instructions:
1. Compare the text against the options.
2. Select the Option IDs (e.g., Option 0, Option 2) that strictly match the MALICIOUS behavior in the text.
3. If the text is generic, legitimate, or matches none, return empty list.
4. Be precise: Do not select broad techniques if a specific one fits.

Output JSON: {{ "selected_indices": [0, 2] }}"""
    else:                             # v3：现行三条公理
        prompt = f"""CTI Expert Task: Select ATT&CK techniques that strictly match the text.
Text: \"{chunk_text}\"
Options:
{cand_str}
Rules:
1. Relevance: Select ONLY if the text describes specific malicious behavior explicitly matching the option. Do not infer based on external priors.
2. Specificity: If both a parent technique and its sub-technique are viable, select the sub-technique when specific implementation details are present.
3. Benign Rejection: If the text describes generic IT operations or lacks malicious context, return an empty list.
Output JSON: {{ "indices": [0, 2] }}"""

    try:
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            response_format={'type': 'json_object'},
            temperature=0.0
        )
        _payload = json.loads(resp.choices[0].message.content)
        indices = _payload.get("indices", _payload.get("selected_indices", []))
        return [candidates[i] for i in indices if 0 <= i < len(candidates)]
    except Exception as e:
        print(f"   [WARN] LLM call failed: {e}")
        return []


# ================= 4. Three-Stage Inference Pipeline =================
def analyze_report_stages(text, bi_enc, cross_enc, kb_embs, bm25, kb_ids, kb_texts, kb_info,
                          enable_stage2=True, enable_stage3=True, report_id=None):
    windows = get_sliding_windows(text)
    stage1_candidates = set()
    stage2_candidates = set()
    stage3_predictions = set()

    for win_idx, w in enumerate(windows):
        # Stage 1: Dense + Sparse Hybrid Retrieval (Union-based)
        candidates_idx = set()
        w_emb = bi_enc.encode(w, convert_to_tensor=True)
        hits = util.semantic_search(w_emb, kb_embs, top_k=TOP_K_RETRIEVE)[0]
        for hit in hits:
            candidates_idx.add(hit['corpus_id'])
        b_scores = bm25.get_scores(w.lower().split())
        b_top = np.argsort(b_scores)[-TOP_K_RETRIEVE:]
        for i in b_top:
            candidates_idx.add(i)
        if not candidates_idx:
            continue

        s1_ids = set(kb_ids[i] for i in candidates_idx)
        stage1_candidates.update(s1_ids)

        if not enable_stage2:
            continue

        # Stage 2: Cross-Encoder Reranking
        cand_indices = list(candidates_idx)
        cross_inp = [[w, kb_texts[i]] for i in cand_indices]
        # batch_size 调小：单窗候选可达 ~90 个且序列长 512，默认 32 会撑爆 MPS
        scores = cross_enc.predict(cross_inp, batch_size=8)
        top_k_indices = np.argsort(scores)[-TOP_K_RERANK:]
        final_candidates = [kb_ids[cand_indices[i]] for i in top_k_indices]
        stage2_candidates.update(final_candidates)

        if not enable_stage3:
            continue

        # Stage 3: LLM Logic-Constrained Verification
        if final_candidates:
            cand_order = list(final_candidates)
            if SHUFFLE_CANDIDATES and report_id:
                import zlib, random as _rnd
                _r = _rnd.Random(zlib.crc32(f"{report_id}:{win_idx}".encode()))
                _r.shuffle(cand_order)
            confirmed_ids = llm_listwise_select(w, cand_order, kb_info)
            stage3_predictions.update(confirmed_ids)
            if DUMP_WINDOWS:
                WINDOW_RECS.append({"report_id": report_id, "win": win_idx,
                                    "n_cands": len(cand_order),
                                    "cands": list(cand_order),
                                    "sel": list(confirmed_ids)})

    if not enable_stage2:
        return stage1_candidates, stage1_candidates, stage1_candidates
    elif not enable_stage3:
        return stage1_candidates, stage2_candidates, stage2_candidates
    else:
        return stage1_candidates, stage2_candidates, stage3_predictions


# ================= 5. Strict Exact-Match Micro-F1 =================
def compute_strict_micro_f1(all_preds, all_trues):
    """Standard strict exact-match Micro-F1 for multi-label classification.
    Each (sample, label) pair is evaluated independently (standard definition).
    """
    global_tp, global_fp, global_fn = 0, 0, 0
    for pred_set, true_set in zip(all_preds, all_trues):
        pred_set = set(pred_set)
        true_set = set(true_set)
        global_tp += len(pred_set & true_set)
        global_fp += len(pred_set - true_set)
        global_fn += len(true_set - pred_set)

    micro_p = global_tp / (global_tp + global_fp) if (global_tp + global_fp) > 0 else 0
    micro_r = global_tp / (global_tp + global_fn) if (global_tp + global_fn) > 0 else 0
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) > 0 else 0
    return micro_p, micro_r, micro_f1, global_tp, global_fp, global_fn


def bootstrap_ci(all_preds, all_trues, n_bootstrap=1000, alpha=0.05):
    """Compute 95% bootstrap confidence intervals for Micro-F1.
    Resamples (report, prediction, truth) triples with replacement.
    """
    n = len(all_preds)
    f1_samples = []
    rng = np.random.RandomState(42)
    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        bs_preds = [all_preds[i] for i in idx]
        bs_trues = [all_trues[i] for i in idx]
        _, _, f1, _, _, _ = compute_strict_micro_f1(bs_preds, bs_trues)
        f1_samples.append(f1)
    f1_samples = np.sort(f1_samples)
    lower = f1_samples[int(alpha / 2 * n_bootstrap)]
    upper = f1_samples[int((1 - alpha / 2) * n_bootstrap)]
    mean = np.mean(f1_samples)
    return float(lower), float(upper), float(mean)


def save_results(m1_p, m1_r, m1_f1, m1_tp, m1_fp, m1_fn,
                 m2_p, m2_r, m2_f1, m2_tp, m2_fp, m2_fn,
                 m3_p, m3_r, m3_f1, m3_tp, m3_fp, m3_fn,
                 m3_preds, m3_trues,
                 test_idx, kb_count, output_path="evaluation_results.json"):
    """Save ablation results to structured JSON, preserving baseline data if present."""

    # Load existing cached file to preserve baseline results (if any)
    existing = {}
    if os.path.exists(output_path):
        with open(output_path, 'r') as f:
            existing = json.load(f)

    # Compute bootstrap CI for M3
    ci_lower, ci_upper, ci_mean = bootstrap_ci(m3_preds, m3_trues)

    results = {
        "metadata": existing.get("metadata", {
            "description": "Deep-AttacKG evaluation results",
            "dataset": "CTI-1002 test split (N=201)",
            "kb_techniques": kb_count,
            "random_seed": 42,
            "generated_by": "run_main_evaluation.py"
        }),
        "main_results": existing.get("main_results", {}),
        "ablation": [
            {
                "stage": "M1: Hybrid Retrieval Only",
                "precision": round(float(m1_p), 6),
                "recall": round(float(m1_r), 6),
                "micro_f1": round(float(m1_f1), 6),
                "tp": int(m1_tp), "fp": int(m1_fp), "fn": int(m1_fn),
                "primary_gain": "Coverage (Recall)"
            },
            {
                "stage": "M2: + Cross-Encoder Reranking",
                "precision": round(float(m2_p), 6),
                "recall": round(float(m2_r), 6),
                "micro_f1": round(float(m2_f1), 6),
                "tp": int(m2_tp), "fp": int(m2_fp), "fn": int(m2_fn),
                "primary_gain": "Denoising (Precision)"
            },
            {
                "stage": "M3: + Logic Reasoning",
                "precision": round(float(m3_p), 6),
                "recall": round(float(m3_r), 6),
                "micro_f1": round(float(m3_f1), 6),
                "tp": int(m3_tp), "fp": int(m3_fp), "fn": int(m3_fn),
                "primary_gain": "Disambiguation (F1)",
                "bootstrap_ci_95": [ci_lower, ci_upper],
                "bootstrap_ci_mean": ci_mean
            }
        ],
        "bootstrap": {
            "n_iterations": 1000,
            "confidence_level": 0.95,
            "m3_f1_ci_lower": ci_lower,
            "m3_f1_ci_upper": ci_upper
        },
        "test_samples": len(test_idx),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }

    # Preserve LLM ablation from existing cache
    if "llm_ablation" in existing:
        results["llm_ablation"] = existing["llm_ablation"]

    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_path}")


# ================= 6. Main =================
# ================= 6. Prediction Dumping (R3 新增) =================
RECORDS = []


DUMP_PATH = ""
DONE_IDS = set()


def dump_record(stage_enabled, rid, n_win, s1, s2, s3, gt):
    """逐篇记录并立即落盘（追加 + flush），避免长跑中途崩溃丢失进度。"""
    rec = {
        "report_id": rid,
        "n_windows": n_win,
        "stage1": sorted(s1),
        "stage2": sorted(s2),
        "stage3": sorted(s3) if stage_enabled else None,
        "gt": sorted(gt),
        "counts": {"s1": len(s1), "s2": len(s2),
                   "s3": len(s3) if stage_enabled else 0},
    }
    RECORDS.append(rec)
    if DUMP_PATH:
        with open(DUMP_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_done_ids(path):
    """断点续跑：读取已完成的 report_id。"""
    done = set()
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    done.add(json.loads(line)["report_id"])
                except Exception:
                    pass
    return done


def main():
    global QUICK_TEST, QUICK_N, DUMP_PATH, DONE_IDS, PROMPT_VARIANT
    ap = argparse.ArgumentParser(description="Deep-AttacKG main evaluation")
    ap.add_argument("--stages", default="M1,M2,M3",
                    help="逗号分隔，例如 M1,M2（不跑需要 API 的 Stage 3）")
    ap.add_argument("--limit", type=int, default=0, help="仅评测前 N 篇（调试用）")
    ap.add_argument("--dump-predictions", default="",
                    help="逐篇预测落盘路径（jsonl）")
    ap.add_argument("--output", default="results/metrics/metrics_run.json",
                    help="聚合结果输出（默认不覆盖 R2 的 evaluation_results.json）")
    ap.add_argument("--quick", action="store_true", help="快速验证（5 篇）")
    ap.add_argument("--model", default="deepseek-chat", help="LLM 模型名")
    ap.add_argument("--shuffle-candidates", action="store_true",
                    help="打乱候选顺序（顺序不变性检验）")
    ap.add_argument("--dump-windows", default="", help="逐窗口记录（公理合规检验）")
    ap.add_argument("--prompt", default="v3", choices=["v3","v2","v1"],
                    help="提示词版本：v3=现行三条公理；v2=原版两条；v1=最早四条指令")
    ap.add_argument("--all-reports", action="store_true",
                    help="评测全部有效报告（忽略 test_split，用于多划分分析）")
    args = ap.parse_args()

    STAGES = {t.strip().upper() for t in args.stages.split(",") if t.strip()}
    need3 = "M3" in STAGES
    global MODEL_NAME, SHUFFLE_CANDIDATES, DUMP_WINDOWS
    MODEL_NAME = args.model
    SHUFFLE_CANDIDATES = args.shuffle_candidates
    DUMP_WINDOWS = args.dump_windows
    PROMPT_VARIANT = args.prompt
    DUMP_PATH = args.dump_predictions
    DONE_IDS = load_done_ids(DUMP_PATH)
    if DONE_IDS:
        print(f">>> [RESUME] 已存在 {len(DONE_IDS)} 条记录，将跳过已完成报告")
    if args.quick:
        QUICK_TEST = True

    bi_enc, cross_enc, kb_embs, bm25, kb_ids, kb_texts, kb_info = load_system()

    split_path = "test_split.json"
    test_files = None
    if os.path.exists(split_path):
        with open(split_path, "r") as f:
            test_files = set(json.load(f)["test_files"])
        print(f">>> Test split: {len(test_files)} reports (published split)")
    else:
        print(f"   [WARN] {split_path} not found, falling back to re-split")

    json_files = sorted(glob.glob(os.path.join(REPORTS_DIR, "*_ground_truth.json")))
    all_texts, all_labels, all_fnames = [], [], []
    for fpath in json_files:
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            text = data.get("clean_text", "")
            labels = data.get("actual_found_ids", [])
            if text and labels:
                all_texts.append(text)
                all_labels.append(labels)
                all_fnames.append(os.path.basename(fpath))
        except Exception:
            pass
    print(f">>> Valid reports: {len(all_fnames)}")

    if args.all_reports:
        test_idx = list(range(len(all_fnames)))
        print(f"   [ALL-REPORTS] evaluating all {len(test_idx)} valid reports")
    elif test_files is not None:
        test_idx = [i for i, fn in enumerate(all_fnames) if fn in test_files]
    else:
        from sklearn.model_selection import train_test_split as tts
        _, test_idx = tts(list(range(len(all_fnames))), test_size=0.2, random_state=42)
    if QUICK_TEST:
        test_idx = test_idx[:QUICK_N]
        print(f"   [QUICK TEST] only {QUICK_N} reports")
    if args.limit:
        test_idx = test_idx[:args.limit]
        print(f"   [LIMIT] only {args.limit} reports")

    print(f"   Stages: {sorted(STAGES)} | Stage-3 (LLM): {'ON' if need3 else 'OFF'}")

    # ===== 单次遍历，同时产出 M1/M2(/M3) 预测 =====
    m1_preds, m1_trues = [], []
    m2_preds, m2_trues = [], []
    m3_preds, m3_trues = [], []
    todo = [i for i in test_idx if all_fnames[i] not in DONE_IDS]
    print(f"   To evaluate: {len(todo)} reports")
    for i in tqdm(todo, desc="Evaluating"):
        text, true_ids = all_texts[i], set(all_labels[i])
        s1, s2, s3 = analyze_report_stages(
            text, bi_enc, cross_enc, kb_embs, bm25, kb_ids, kb_texts, kb_info,
            enable_stage2=True, enable_stage3=need3, report_id=all_fnames[i])
        m1_preds.append(s1); m1_trues.append(true_ids)
        m2_preds.append(s2); m2_trues.append(true_ids)
        if need3:
            m3_preds.append(s3); m3_trues.append(true_ids)
        dump_record(need3, all_fnames[i],
                    len(get_sliding_windows(text)), s1, s2, s3, true_ids)
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    if DUMP_PATH:
        print(f"\n[DUMP] 累计 {len(RECORDS)} 条本次记录；文件 {DUMP_PATH}")
    if DUMP_WINDOWS and WINDOW_RECS:
        import json as _j
        with open(DUMP_WINDOWS, "w", encoding="utf-8") as _f:
            for _r in WINDOW_RECS:
                _f.write(_j.dumps(_r, ensure_ascii=False) + "\n")
        print(f"[DUMP-WINDOWS] {len(WINDOW_RECS)} 次 LLM 调用已写入 {DUMP_WINDOWS}")

    m1_p, m1_r, m1_f1, m1_tp, m1_fp, m1_fn = compute_strict_micro_f1(m1_preds, m1_trues)
    m2_p, m2_r, m2_f1, m2_tp, m2_fp, m2_fn = compute_strict_micro_f1(m2_preds, m2_trues)
    if need3:
        m3_p, m3_r, m3_f1, m3_tp, m3_fp, m3_fn = compute_strict_micro_f1(m3_preds, m3_trues)
    else:
        m3_p = m3_r = m3_f1 = m3_tp = m3_fp = m3_fn = 0

    print("\n" + "="*62)
    print(">>> ABLATION SUMMARY (Strict Exact-Match Micro-F1)")
    print("="*62)
    print(f"{'Stage':<26} {'Precision':>10} {'Recall':>10} {'Micro-F1':>10}")
    print("-"*58)
    for name, p_, r_, f_, tp_, fp_, fn_ in [
            ("M1: Hybrid Retrieval", m1_p, m1_r, m1_f1, m1_tp, m1_fp, m1_fn),
            ("M2: + Cross-Encoder", m2_p, m2_r, m2_f1, m2_tp, m2_fp, m2_fn)]:
        print(f"{name:<26} {p_*100:>9.2f}% {r_*100:>9.2f}% {f_*100:>9.2f}%   "
              f"(TP={tp_} FP={fp_} FN={fn_})")
    if need3:
        print(f"{'M3: + LLM Reasoning':<26} {m3_p*100:>9.2f}% {m3_r*100:>9.2f}% "
              f"{m3_f1*100:>9.2f}%   (TP={m3_tp} FP={m3_fp} FN={m3_fn})")
    print("="*62)

    if need3:
        save_results(m1_p, m1_r, m1_f1, m1_tp, m1_fp, m1_fn,
                     m2_p, m2_r, m2_f1, m2_tp, m2_fp, m2_fn,
                     m3_p, m3_r, m3_f1, m3_tp, m3_fp, m3_fn,
                     m3_preds, m3_trues, test_idx, len(kb_texts),
                     output_path=args.output)
    else:
        print("   [INFO] Stage 3 未运行，跳过 evaluation_results 写入。")


if __name__ == "__main__":
    main()
