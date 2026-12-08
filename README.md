# Deep-AttacKG

**Deep-AttacKG: A Logic-Based Framework for Zero-Shot CTI Identification via Semantic Manifold Alignment**

*Applied Soft Computing* — ASOC-D-26-00148R2 (minor revision)

---

## Overview

Deep-AttacKG maps unstructured Cyber Threat Intelligence (CTI) reports to MITRE ATT&CK techniques **without any target-domain supervision**. It decouples the problem into three stages:

```
report ──sliding window──┬─ Stage 1  Hybrid retrieval   (Bi-Encoder dense + BM25 sparse, top-50 per window, unioned)
                         ├─ Stage 2  Cross-encoder reranking (top-10 per window)
                         └─ Stage 3  LLM logic gate   (constraint-based selection from the 10 candidates)
```

* **Stages 1–2** run locally with fine-tuned encoders and require no API.
* **Stage 3** calls `deepseek-chat` (temperature 0.0).
* Final metrics use **hierarchy-aware matching** (exact, plus parent–child, greedy one-to-one).

---

## Quick Start

```bash
conda create -n deep_attackg python=3.10 -y
conda activate deep_attackg
pip install -r requirements.txt

export DEEPSEEK_API_KEY=sk-xxxxxxxx     # required only for Stage 3

python 00_check_env.py --api            # verify data, models, packages, API
python 03_eval_main.py --stages M1,M2   # Stages 1–2 only, no API needed (~35 min / 201 reports)
```

A detailed experiment runbook is provided in **[`EXPERIMENTS.md`](EXPERIMENTS.md)**.

---

## Repository Structure

```
├── 00_check_env.py                  Environment and data self-check
├── 01_train_bi_encoder.py           Bi-Encoder training (InfoNCE)
├── 02_train_cross_encoder.py        Cross-Encoder training
├── 03_eval_main.py                  ★ Main evaluation: stages 1–3, ablation, prediction dump
├── 04_eval_tram.py                  TRAM external validation (strict + hierarchy-aware)
├── 05_analysis_tail_perclass.py     Tail-stratum and per-class distributions (Tables 9)
├── 06_analysis_multisplit.py        Multi-split significance (Table 10)
├── 07_analysis_failure_modes.py     Error attribution (Table 11)
├── 08_analysis_consistency.py       Logical-consistency checks (Table 12)
├── 09_analysis_macro.py             Macro/micro evaluation and per-class breakdown
├── 10_baseline_acrcnn.py            ACRCNN supervised baseline
├── 11_baseline_acrcnn_logging.py    ACRCNN with per-epoch logging
├── 12_fig_dataset.py                Figure 3  — dataset statistics
├── 13_fig_sensitivity_sweep.py      Figure 4  — K1/K2 sweep (step 1)
├── 13b_fig_sensitivity_plot.py      Figure 4  — plotting (step 2)
├── 14_fig_learning_curve.py         Figure 5  — learning curve
├── 15_fig_perf_ablation.py          Figure 6  — performance and ablation
├── 16_fig_robustness.py             Figure 7  — long-tail robustness
├── 17_fig_latency.py                Figure 8b — latency breakdown
├── 18_fig_case_study.py             Figure 9 / Table 8 — case study
├── 19_analysis_macro_volatility.py  Macro-F1 volatility of the ACRCNN re-implementation
├── utils_kb_filter.py               Knowledge-base filtering utility
├── utils_repro_check.py             Metric-convention comparison utility
│
├── results/
│   ├── predictions/                 Per-report predictions (jsonl) — core reproducibility artefact
│   ├── metrics/                     All metric files
│   └── figures/                     Generated figures
├── logs/                            Run logs
├── requirements.txt
└── EXPERIMENTS.md                   Detailed runbook
```

---

## Data and Model Weights

| Resource | Location | Source |
|---|---|---|
| CTI-1002 corpus | `CTI_reports/` | 1,002 reports with `*_ground_truth.json` |
| ATT&CK knowledge base | `attack-pattern/` | [MITRE CTI](https://github.com/mitre/cti), Enterprise v15 (679 techniques after filtering) |
| BEDR alignment set | `BEDR_resampled_dataset.csv` | 21,453 (text, technique) pairs |
| BEDR vectors | `D_BEDR.npz` | [BEDR release](https://github.com/Yu000910/BEDR/releases) |
| Evaluation split | `test_split.json` | 801 train / 201 test, `random_state=42` |
| Bi-Encoder | `cti_model_20k_finetuned/` | [HuggingFace](https://huggingface.co/Andou2yu/deep-attackg-bi-encoder) |
| Cross-Encoder | download into `cti_reranker_final/` | [HuggingFace](https://huggingface.co/Andou2yu/deep-attackg-cross-encoder) |
| TRAM benchmark | `TRAM/multi_label.json` | [MITRE TRAM](https://github.com/center-for-threat-informed-defense/tram) |

Model weights are not stored in this repository: the Bi-Encoder and Cross-Encoder are obtained from the HuggingFace links above (the training scripts `01_`/`02_` regenerate them from BEDR), and `attack-pattern/`, `TRAM/` and `D_BEDR.npz` must be downloaded from the sources listed.

---

## Reproducing the Reported Results

```bash
# Main results and ablation (Tables 3 and 5), full corpus
python 03_eval_main.py --all-reports --stages M1,M2,M3 \
    --dump-predictions results/predictions/pred_flash_1002.jsonl

# TRAM external validation (Table 7)
python 04_eval_tram.py

# Round-3 analyses (Tables 9–12)
P=results/predictions/pred_flash_1002.jsonl
python 05_analysis_tail_perclass.py $P
python 06_analysis_multisplit.py    $P
python 07_analysis_failure_modes.py $P
python 09_analysis_macro.py         $P
python 08_analysis_consistency.py
```

Per-report predictions for all experiments in the paper are already included under
`results/predictions/`, so the analyses in Tables 9–12 can be reproduced without any API call.

### Table and Figure Mapping

| Paper element | Script | Data file |
|---|---|---|
| Table 3 (main results) | `03_eval_main.py` | `results/metrics/metrics_paper_tables.json` |
| Table 5 (ablation) | `03_eval_main.py` | same |
| Table 7 (TRAM) | `04_eval_tram.py` | printed / logged |
| Table 9 (per-class distribution) | `05_analysis_tail_perclass.py` | `metrics_tail_perclass_multisplit.json` |
| Table 10 (multi-split) | `06_analysis_multisplit.py` | `metrics_multisplit.json` |
| Table 11 (error attribution) | `07_analysis_failure_modes.py` | `metrics_failure_modes.json` |
| Table 12 (consistency) | `08_analysis_consistency.py` | stdout |
| Figure 3 (dataset statistics) | `12_fig_dataset.py` | BEDR CSV |
| Figure 4 (parameter sensitivity) | `13_fig_sensitivity_sweep.py` → `13b_fig_sensitivity_plot.py` | `metrics_sensitivity.json` |
| Figure 5 (learning curve) | `11_baseline_acrcnn_logging.py` → `14_fig_learning_curve.py` | `metrics_learning_curve.json` |
| Figure 6 (performance/ablation) | `15_fig_perf_ablation.py` | `metrics_paper_tables.json` |
| Figure 7 (long-tail robustness) | `16_fig_robustness.py` | `metrics_strata_figure7.json` |
| Figure 8b (latency) | `17_fig_latency.py` | runtime measurement |
| Figure 9 (case study) | `18_fig_case_study.py` | `metrics_case_study.json` |

---

## Evaluation Convention

Two matching conventions are used in the paper, and the difference is material (about 4–5 points of Micro-F1 on this benchmark):

| Convention | Definition | Typical effect on Micro-F1 (1,002 reports) |
|---|---|---|
| Strict exact match | predicted ID must equal the annotated ID | about 5 points lower |
| **Hierarchy-aware** | exact, or parent↔child, greedy one-to-one | **the convention used in the paper** |
| Hierarchy + siblings | additionally accepts siblings under a common parent | about 1 point higher |

The reported results use the **hierarchy-aware** convention, the same definition used for the TRAM
hierarchy-aware metric in Section 4.3.6. `utils_repro_check.py` reports all conventions side by side.

---

## API Reproducibility Notes

* **Provider / endpoint**: DeepSeek — `https://api.deepseek.com`
* **Model**: `deepseek-chat` (a service alias; it currently resolves to `deepseek-flash`; the returned `model` field reports the resolution)
* **Decoding**: `temperature = 0.0`, `response_format = {"type": "json_object"}`
* **Determinism**: the API is *not* bit-reproducible even at `temperature = 0`; re-running the same 50 reports with identical settings changed Micro-F1 by about 2.5 points in our measurements. Reported values should therefore be read with this run-to-run variance in mind.
* **Other backends**: `deepseek-v4-pro` is also available; it is roughly five times slower per report.

No API key is stored in this repository; Stage 3 reads `DEEPSEEK_API_KEY` from the environment.

---

## License

MIT — see [`LICENSE`](LICENSE).
