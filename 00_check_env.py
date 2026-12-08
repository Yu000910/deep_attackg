#!/usr/bin/env python3
"""
00_check_env.py — 运行环境与数据自检

在你跑任何实验之前，先执行本脚本，确认：
  1. Python 依赖是否齐全
  2. 数据、知识库、模型权重是否就位
  3. 测试划分是否完整（801/201）
  4. LLM API 是否连通（可选）

用法：
    python 00_check_env.py
    DEEPSEEK_API_KEY=sk-xxx python 00_check_env.py --api
"""
import argparse
import glob
import json
import os
import sys

OK, FAIL, WARN = "✅", "❌", "⚠️ "


def check_packages():
    print("── 1. Python 依赖 ──")
    need = {
        "torch": "torch", "sentence_transformers": "sentence-transformers",
        "rank_bm25": "rank_bm25", "openai": "openai", "sklearn": "scikit-learn",
        "numpy": "numpy", "pandas": "pandas", "tqdm": "tqdm",
    }
    missing = []
    for mod, pkg in need.items():
        try:
            m = __import__(mod)
            print(f"  {OK} {mod:<24} {getattr(m, '__version__', '?')}")
        except Exception:
            print(f"  {FAIL} {mod:<24} 缺失（pip install {pkg}）")
            missing.append(pkg)
    if missing:
        print(f"\n  → 请先安装：pip install -r requirements.txt")
    return not missing


def check_data():
    print("\n── 2. 数据与知识库 ──")
    ok = True
    gt = glob.glob("CTI_reports/*_ground_truth.json")
    print(f"  {OK if len(gt) == 1002 else FAIL} CTI_reports         {len(gt)} / 1002 篇带标注报告")
    ok &= len(gt) == 1002

    kb = glob.glob("attack-pattern/*.json")
    print(f"  {OK if kb else FAIL} attack-pattern      {len(kb)} 个 ATT&CK 技术文件（过滤后 679 类）")
    ok &= bool(kb)

    if os.path.exists("BEDR_resampled_dataset.csv"):
        print(f"  {OK} BEDR_resampled_dataset.csv  {os.path.getsize('BEDR_resampled_dataset.csv')/1e6:.1f} MB")
    else:
        print(f"  {FAIL} BEDR_resampled_dataset.csv 缺失"); ok = False

    if os.path.exists("TRAM/multi_label.json"):
        print(f"  {OK} TRAM/multi_label.json")
    else:
        print(f"  {WARN} TRAM 数据缺失（仅影响 04_eval_tram.py）")

    if os.path.exists("test_split.json"):
        d = json.load(open("test_split.json"))
        print(f"  {OK} test_split.json      训练 {d['train_size']} / 测试 {d['test_size']}")
        ok &= d["test_size"] == 201
    else:
        print(f"  {FAIL} test_split.json 缺失"); ok = False
    return ok


def check_models():
    print("\n── 3. 模型权重 ──")
    ok = True
    for name, path in (("Bi-Encoder", "cti_model_20k_finetuned"), ("Cross-Encoder", "cti_reranker_final")):
        w = os.path.join(path, "model.safetensors")
        if os.path.exists(w):
            print(f"  {OK} {name:<14} {os.path.getsize(w)/1e6:.0f} MB")
        else:
            print(f"  {FAIL} {name:<14} {w} 缺失"); ok = False
    return ok


def check_api():
    print("\n── 4. LLM API ──")
    key = os.environ.get("DEEPSEEK_API_KEY", "")
    if not key or key.startswith("your-"):
        print(f"  {WARN} 未设置 DEEPSEEK_API_KEY（Stage 3 需要）")
        print("       export DEEPSEEK_API_KEY=sk-xxxx")
        return False
    try:
        from openai import OpenAI
        c = OpenAI(api_key=key, base_url="https://api.deepseek.com")
        models = [m.id for m in c.models.list().data]
        print(f"  {OK} 已连接；可用模型：{models}")
        r = c.chat.completions.create(model="deepseek-chat",
                                      messages=[{"role": "user", "content": "hi"}], max_tokens=5)
        print(f"  {OK} deepseek-chat → 实际路由：{r.model}")
        return True
    except Exception as e:
        print(f"  {FAIL} API 调用失败：{type(e).__name__}: {str(e)[:120]}")
        return False


def check_results():
    print("\n── 5. 已有结果（可跳过重跑）──")
    for d in ("results/predictions", "results/metrics", "results/figures"):
        files = os.listdir(d) if os.path.isdir(d) else []
        print(f"  {OK if files else WARN} {d:<24} {len(files)} 个文件")
        for f in sorted(files):
            print(f"       - {f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", action="store_true", help="同时测试 LLM API 连通性")
    args = ap.parse_args()

    print("=" * 62)
    print("Deep-AttacKG 环境自检")
    print("=" * 62)
    a = check_packages()
    b = check_data()
    c = check_models()
    if args.api:
        check_api()
    check_results()
    print("\n" + "=" * 62)
    if a and b and c:
        print(f"{OK} 核心环境就绪。建议下一步：python 03_eval_main.py --stages M1,M2（免 API）")
    else:
        print(f"{FAIL} 存在缺失项，请先按上面提示补齐。")
    print("=" * 62)
    sys.exit(0 if (a and b and c) else 1)


if __name__ == "__main__":
    main()
