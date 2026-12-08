# Deep-AttacKG 实验手册（EXPERIMENTS）

> 面向作者本人的完整实验说明。目标是：**下次拿到这个文件夹，照着第 9 节的命令序列，就能重跑出论文里所有表和图。**
>
> 配套文件：`README.md`（英文，面向公开仓库）、`results/`（已跑出的结果）、`logs_archive/`（历史日志，在上层目录）。

---

## 1. 这个项目在做什么

把非结构化 CTI 报告映射到 MITRE ATT&CK 技术标签，三阶段流水线：

```
报告 ──滑窗切分──┬─ Stage 1  混合检索（Bi-Encoder 稠密 + BM25 稀疏，每窗 Top-50 取并集）
                 ├─ Stage 2  Cross-Encoder 精排（每窗 Top-10）
                 └─ Stage 3  LLM 逻辑门（逐窗从 10 个候选里挑，跨窗取并集）
```

- **Stage 1/2** 用 BEDR 数据集微调过的本地编码器，**不需要 API**；
- **Stage 3** 调 DeepSeek API，`temperature=0.0`；
- 最终指标：**层级感知匹配**（精确 + 父-子互认，贪心一对一）。

---

## 2. 环境准备

```bash
conda create -n deep_attackg python=3.10 -y
conda activate deep_attackg
pip install -r requirements.txt
```

**必须设置的 API key**（Stage 3 用；不设则只能跑 Stage 1/2）：

```bash
export DEEPSEEK_API_KEY=sk-xxxxxxxx
```

> ⚠️ 代码里**不再硬编码 key**，一律从环境变量读。发布前务必确认没有残留。

**硬件建议**：有任何 GPU（CUDA / Apple MPS）都比 CPU 快一个数量级。本机为 Apple Silicon（MPS）。

---

## 3. 数据与模型

| 资源 | 路径（本目录下） | 来源 | 说明 |
|---|---|---|---|
| CTI-1002 语料 | `CTI_reports/` | 自建 | 1,002 篇 `.txt` + 1,002 个 `*_ground_truth.json` |
| ATT&CK 知识库 | `attack-pattern/` | MITRE enterprise-attack v15 | 823 个文件，过滤后 **679 类** |
| BEDR 对齐集 | `BEDR_resampled_dataset.csv` | 自建 | 21,453 条 (文本, 技术) 对 |
| BEDR 向量 | `D_BEDR.npz` | 自建 | 68 MB |
| 评测划分 | `test_split.json` | 自建 | 801 训练 / 201 测试，`random_state=42` |
| Bi-Encoder | `cti_model_20k_finetuned/` | 微调产物 | 437 MB |
| Cross-Encoder | `cti_reranker_final/` | 微调产物 | 91 MB |
| TRAM 外部基准 | `TRAM/multi_label.json` | MITRE 公开 | 仅 `04_eval_tram.py` 需要 |

> 大数据目录在本机以**符号链接**方式接入，指向 `deep_attackg/` 与 `5_BEDR/`。若在新机器上重建，把这些目录放到本文件夹下同名即可，脚本全部用相对路径。

**关于 `report_id` 重复**：1,002 个文件中有 800 个不同 `report_id`，另 202 个是**编号复用**（如 `report_1` 有三个版本，正文与标注各不相同）。它们是**独立的报告样本**，不是重复数据。

---

## 4. 目录结构

```
code/
├── 00_check_env.py                 环境自检（先跑这个）
├── 01_train_bi_encoder.py          训练 Bi-Encoder（InfoNCE）
├── 02_train_cross_encoder.py       训练 Cross-Encoder
├── 03_eval_main.py                 ★主评估：Stage1/2/3 全流程 + 消融 + 预测落盘
├── 04_eval_tram.py                 TRAM 外部验证（严格 / 层级感知双指标）
├── 05_analysis_tail_perclass.py    尾类分层 + 逐类分布 + 多划分（R3 新增）
├── 06_analysis_multisplit.py       多随机划分显著性（R3 新增）
├── 07_analysis_failure_modes.py    失败模式归因（R3 新增）
├── 08_analysis_consistency.py      逻辑一致性四项检验（R3 新增）
├── 09_analysis_macro.py            Macro/Micro 双口径 + 每类明细（R3 新增）
├── 10_baseline_acrcnn.py           ACRCNN 基线
├── 11_baseline_acrcnn_logging.py   ACRCNN + 逐 epoch 日志（学习曲线用）
├── 12_fig_dataset.py               图 3：数据集统计
├── 13_fig_sensitivity_sweep.py     图 4 第 1 步：K1/K2 参数扫描
├── 13b_fig_sensitivity_plot.py     图 4 第 2 步：绘图
├── 14_fig_learning_curve.py        图 5：学习曲线
├── 15_fig_perf_ablation.py         图 6：性能与消融
├── 16_fig_robustness.py            图 7：长尾鲁棒性
├── 17_fig_latency.py               图 8b：延迟分解
├── 18_fig_case_study.py            图 9 / 表 8：案例分析
├── 18b_fig_case_plot.py            案例绘图辅助
├── utils_kb_filter.py              知识库过滤工具
├── utils_repro_check.py            指标口径对照工具（排查复现问题用）
├── utils_debug_legacy.py           早期调试脚本（保留备查）
├── results/
│   ├── predictions/                逐篇预测（jsonl）★核心可复现产物
│   ├── metrics/                    所有指标 json
│   └── figures/                    生成的图
└── logs/                           本次运行的日志
```

---

## 5. 实验总表

| 编号 | 实验 | 命令 | 需 API | 耗时（201 篇） | 耗时（1002 篇） |
|---|---|---|---|---|---|
| E0 | 环境自检 | `python 00_check_env.py --api` | 否 | 秒级 | — |
| E1 | 训练 Bi-Encoder | `python 01_train_bi_encoder.py` | 否 | — | ~40 分钟 |
| E2 | 训练 Cross-Encoder | `python 02_train_cross_encoder.py` | 否 | — | ~30 分钟 |
| E3a | Stage1+2（免 API） | `python 03_eval_main.py --stages M1,M2` | 否 | **~35 分钟** | ~3 小时 |
| E3b | 全流程含 Stage3 | `python 03_eval_main.py --stages M1,M2,M3` | **是** | **~1 小时** | **~4 小时** |
| E4 | TRAM 外部验证 | `python 04_eval_tram.py` | 是 | 50 篇 ≈ 40 分钟 | — |
| E5 | 尾类/逐类/多划分 | `python 05_analysis_tail_perclass.py <preds>` | 否 | 秒级 | 秒级 |
| E6 | 多划分显著性 | `python 06_analysis_multisplit.py <preds>` | 否 | 秒级 | 秒级 |
| E7 | 失败模式 | `python 07_analysis_failure_modes.py <preds>` | 否 | 秒级 | 秒级 |
| E8 | 逻辑一致性 | `python 08_analysis_consistency.py` | 否 | 秒级 | 秒级 |
| E9 | Macro 口径 | `python 09_analysis_macro.py <preds>` | 否 | 秒级 | 秒级 |
| E10 | ACRCNN 基线 | `python 10_baseline_acrcnn.py` | 否 | ~20 分钟 | — |
| E11 | 图件 | 见第 7 节 | 部分 | 分钟级 | — |

---

## 6. 逐项详解

### E0 环境自检（每次开工先跑）

```bash
python 00_check_env.py --api
```

检查：依赖 → 数据 → 模型权重 → API 连通性 → 已有结果。
若报 `deepseek-chat → 实际路由: deepseek-flash`，说明 `deepseek-chat` 是别名。

---

### E3 主评估（最重要）

```bash
# ① 只跑 Stage1+2，不需要 key，先确认流水线通
python 03_eval_main.py --stages M1,M2 \
    --dump-predictions results/predictions/pred_flash_201.jsonl \
    --output results/metrics/metrics_main_201.json

# ② 全流程（含 Stage3）
python 03_eval_main.py --stages M1,M2,M3 \
    --dump-predictions results/predictions/pred_flash_201.jsonl \
    --output results/metrics/metrics_main_201.json

# ③ 全语料（多划分分析需要）
python 03_eval_main.py --all-reports --stages M1,M2,M3 \
    --dump-predictions results/predictions/pred_flash_1002.jsonl
```

**关键参数**

| 参数 | 作用 |
|---|---|
| `--stages` | 跑哪几个阶段；`M1,M2` 免 API |
| `--all-reports` | 忽略 201 划分，评测全部 1,002 篇（**多划分分析的前提**） |
| `--limit N` | 只跑前 N 篇（调试） |
| `--dump-predictions` | **逐篇预测落盘**，后续所有分析都依赖它 |
| `--dump-windows` | 逐窗口记录（公理合规检验用） |
| `--model` | LLM 模型名（`deepseek-flash` / `deepseek-v4-pro` / 别名 `deepseek-chat`） |
| `--prompt` | 提示词版本 `v3`（三公理，论文用）/ `v2`（两规则）/ `v1`（最早四指令） |
| `--shuffle-candidates` | 打乱候选顺序（顺序不变性检验） |

**输出 jsonl 的字段**（后续分析全靠它）：

```json
{"report_id": "...", "n_windows": 11,
 "stage1": [...380 个候选...], "stage2": [...79 个...], "stage3": [...13 个...],
 "gt": [...10 个真值...], "counts": {"s1":380,"s2":79,"s3":13}}
```

**断点续跑**：脚本会读取 `--dump-predictions` 里已有的 `report_id` 并跳过，因此被中断后**原命令重跑即可**。

---

### E4 TRAM 外部验证

```bash
python 04_eval_tram.py
```
固定 `random.seed(42)` 抽 50 篇，输出严格 / 层级感知双指标。耗时约 40 分钟。

---

### E5~E9 四项分析（全部离线，秒级）

```bash
P=results/predictions/pred_flash_1002.jsonl

python 05_analysis_tail_perclass.py $P --json results/metrics/m_tail.json
python 06_analysis_multisplit.py    $P --seeds 42,7,13,21,2024 --json results/metrics/m_split.json
python 07_analysis_failure_modes.py $P --json results/metrics/m_failure.json
python 08_analysis_consistency.py
python 09_analysis_macro.py         $P --boot 1000 --json results/metrics/m_macro.json
```

`08_analysis_consistency.py` 无需参数，它直接读 `results/predictions/` 下的五份预测文件（见第 8 节）。

---

## 7. 图件生成（对应论文图表）

| 论文元素 | 命令 | 依赖 |
|---|---|---|
| 图 3 数据集统计 | `python 12_fig_dataset.py` | BEDR CSV |
| 图 4 参数敏感性 | `python 13_fig_sensitivity_sweep.py` → `13b_fig_sensitivity_plot.py` | API |
| 图 5 学习曲线 | `python 11_baseline_acrcnn_logging.py` → `14_fig_learning_curve.py` | 本地 |
| 图 6 性能与消融 | `python 15_fig_perf_ablation.py` | `metrics_paper_tables.json` |
| 图 7 长尾鲁棒性 | `python 16_fig_robustness.py` | `metrics_strata_figure7.json` |
| 图 8b 延迟 | `python 17_fig_latency.py` | API |
| 图 9 / 表 8 案例 | `python 18_fig_case_study.py` | API |

产物统一写入 `results/figures/`。

---

## 8. 已有预测文件一览（可直接复用，免重跑）

| 文件 | 规模 | 用途 |
|---|---|---|
| `pred_flash_1002.jsonl` | 1,002 篇 | **主结果**；表 3/5、E5–E9 全部分析的输入 |
| `pred_flash_promptv2_201.jsonl` | 201 篇 | 提示词敏感性（v2 变体） |
| `pred_flash_rerun_50.jsonl` | 50 篇 | 确定性检验（同设置重跑） |
| `pred_flash_shuffled_50.jsonl` | 50 篇 | 候选顺序不变性 |
| `pred_v4pro_50.jsonl` | 50 篇 | 模型依赖性（`deepseek-v4-pro`） |
| `windows_flash_50.jsonl` | 613 次调用 | 窗口级公理合规 |

---

## 9. 从零完整复现（一条龙）

```bash
export DEEPSEEK_API_KEY=sk-xxxx
python 00_check_env.py --api                    # 1. 自检

# 2. 训练（若已有权重可跳过）
python 01_train_bi_encoder.py
python 02_train_cross_encoder.py

# 3. 主实验（约 4 小时，建议后台跑）
python 03_eval_main.py --all-reports --stages M1,M2,M3 \
    --dump-predictions results/predictions/pred_flash_1002.jsonl

# 4. TRAM（约 40 分钟）
python 04_eval_tram.py

# 5. 四项分析（秒级）
P=results/predictions/pred_flash_1002.jsonl
python 05_analysis_tail_perclass.py $P
python 06_analysis_multisplit.py $P
python 07_analysis_failure_modes.py $P
python 09_analysis_macro.py $P

# 6. 一致性四项（依赖已有的 50 篇对比预测）
python 08_analysis_consistency.py

# 7. 图件
for s in 12_fig_dataset.py 14_fig_learning_curve.py 15_fig_perf_ablation.py \
         16_fig_robustness.py 18_fig_case_study.py; do python $s; done
```

---

## 10. 复现时的五个注意事项

### 注意 1：匹配口径决定指标水平（严格 vs 层级感知）

同一份预测，换匹配口径，指标能差 4~5 个百分点：

| 口径 | 说明 | 相对影响（1,002 篇） |
|---|---|---|
| 严格精确 | `T1059.001` 必须等于 `T1059.001` | 比层级感知低约 5 点 |
| **层级感知** | 精确优先，其次父子互认，**贪心一对一** | **论文采用的口径** |
| 再加兄弟 | 同父的兄弟技术也算对 | 比层级感知高约 1 点 |

> **论文采用「层级感知」口径**（与 §4.3.6 的 TRAM 指标同一定义）。
> 报告数字前**务必确认用的是哪一个口径**，不同口径下的数值不可直接相互比较。
> `utils_repro_check.py` 可以一次性列出所有口径下的结果，排查时用它。

### 注意 2：Stage 3 在 T=0 下不是严格确定性的

同一批 50 篇、相同参数重跑：**只有 2% 的输出完全一致**，逐篇 Jaccard 0.726，
**Micro-F1 波动约 2.5 个百分点**。

含义：
- 论文所报数值与单次复现值之间存在 2~3 个点的差异，属于该阶段的正常运行波动；
- 任何"精确复现"的声明都要留余量；
- 需要严格对比时，应固定随机种子并多次运行取均值。

### 注意 3：`deepseek-chat` 是别名，实际路由到 `deepseek-flash`

```python
# 返回体的 model 字段会告诉你真实路由
r = client.chat.completions.create(model="deepseek-chat", ...)
print(r.model)   # → "deepseek-flash"
```

当前可用模型只有 **`deepseek-flash`** 和 **`deepseek-v4-pro`**。
`deepseek-v4-pro` 极慢（约 **195 秒/篇**，flash 只要 17~37 秒），跑 200 篇需 9 小时以上，**成本要提前估算**。

### 注意 4：MPS 显存会溢出，必须做三件事

现象：跑几十篇后进程被系统杀掉（`exit 137`）。

```bash
# ① Cross-Encoder 批量降到 8（代码里已改）
# ② 每篇结束后清缓存（代码里已有）
torch.mps.empty_cache()
# ③ 加内存上限开关 + 外部自动重启
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
```

长时间跑建议用**重启循环**（脚本支持断点续跑）：

```bash
for i in $(seq 1 10); do
  n=$(wc -l < results/predictions/pred.jsonl 2>/dev/null || echo 0)
  [ "$n" -ge 1002 ] && break
  python 03_eval_main.py --all-reports --stages M1,M2,M3 \
      --dump-predictions results/predictions/pred.jsonl
done
```

### 注意 5：`report_id` 有编号复用

1,002 个文件中只有 800 个不同 `report_id`，202 个是编号复用（内容不同）。
**按 `report_id` 建索引会覆盖**，涉及聚合时请用**文件名**作主键。

---

## 11. 结果 → 论文图表对应

| 论文元素 | 数据来源 | 脚本 |
|---|---|---|
| 表 3 主结果 | `metrics_paper_tables.json` | `03_eval_main.py` |
| 表 5 消融 | 同上 | `03_eval_main.py`（M1/M2/M3） |
| 表 7 TRAM | `04_eval_tram.py` 输出 | `04_eval_tram.py` |
| 图 7 长尾鲁棒性 | `metrics_strata_figure7.json` | `16_fig_robustness.py` |
| **表 9 逐类分布×分层** | `metrics_tail_perclass_multisplit.json` | `05_analysis_tail_perclass.py` |
| **表 10 多划分** | `metrics_multisplit.json` | `06_analysis_multisplit.py` |
| **表 11 误差归因** | `metrics_failure_modes.json` | `07_analysis_failure_modes.py` |
| **表 12 一致性** | `08_analysis_consistency.py` 输出 | `08_analysis_consistency.py` |

（表 9–12 为第三轮小修新增，对应审稿意见 5-1、5-2。）

---

## 12. 时间与成本估算

| 任务 | 无需 API | 需 API |
|---|---|---|
| Stage 1+2，201 篇 | 35 分钟 | — |
| Stage 1+2，1002 篇 | 3 小时 | — |
| Stage 3，201 篇 | — | ~1 小时 |
| Stage 3，1002 篇 | — | ~4 小时 |
| TRAM 50 篇 | — | ~40 分钟 |
| v4-pro 50 篇 | — | ~2.7 小时 |
| 四项分析 | 秒级 | — |

---

## 13. 故障排查

| 现象 | 原因 | 处理 |
|---|---|---|
| `Loaded 0 techniques` | 当前目录不是 code/，相对路径失效 | `cd` 到 code/ 再跑 |
| 进程被 kill（137） | MPS 显存溢出 | 见坑 4 |
| `401 Unauthorized` | 未设 `DEEPSEEK_API_KEY` | `export` 后重跑 |
| 指标与论文差 4~5pp | 用了严格口径 | 换层级感知口径（坑 1） |
| 指标与论文差 2~3pp | Stage 3 随机性 | 正常（坑 2） |
| 多划分结果异常小 | 预测文件未覆盖全部 1002 篇 | 先跑 `--all-reports` |
| `ModuleNotFoundError: rank_bm25` | 依赖缺失 | `pip install -r requirements.txt` |

---

## 14. 一句话总结

> **改任何一个数字前，先确认三件事：① 用的是哪个匹配口径；② 预测文件覆盖多少篇；③ Stage 3 跑了几次。** 这三件事任一不同，指标就会不同，而模型本身可能完全没变。
