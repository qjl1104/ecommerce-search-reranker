"""
一键对比多个模型在同一 test 集上的 NDCG@10 / AUC。
用于输出 baseline vs 蒸馏 的差距表,填 README Results。

用法:
  python scripts/evaluate_compare.py \
      --test_data data/test.csv \
      --models BAAI/bge-reranker-base=zero-shot \
               output/baseline_model/best=baseline \
               output/distilled_model/best=distilled
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluate import evaluate


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--test_data", type=str, default="data/test.csv")
    p.add_argument(
        "--models", nargs="+", required=True,
        help="格式: PATH=NAME 或 HF_ID=NAME,可多个",
    )
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--max_length", type=int, default=256)
    p.add_argument("--output_json", type=str, default="output/compare.json")
    return p.parse_args()


def main():
    args = parse_args()
    results = {}

    for spec in args.models:
        if "=" in spec:
            path, name = spec.split("=", 1)
        else:
            path, name = spec, Path(spec).name

        print("\n" + "#" * 60)
        print(f"# [{name}] path={path}")
        print("#" * 60)

        # 零样本路径:允许传 HuggingFace model id
        is_hf_id = "/" in path and not Path(path).exists()
        if is_hf_id:
            os.environ.pop("TRANSFORMERS_OFFLINE", None)
            os.environ.pop("HF_HUB_OFFLINE", None)

        r = evaluate(
            model_path=path,
            test_data_path=args.test_data,
            k=args.k,
            batch_size=args.batch_size,
            max_length=args.max_length,
        )
        results[name] = {
            "path": path,
            "AUC": r["AUC"],
            f"NDCG@{args.k}": r[f"NDCG@{args.k}"],
            "num_queries": r["num_queries"],
            "num_samples": r["num_samples"],
        }

    # 写 JSON
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # 出对比表
    print("\n" + "=" * 72)
    print(" 模型对比 (越高越好)")
    print("=" * 72)
    print(f"{'Model':<25s} | {'AUC':>10s} | {f'NDCG@{args.k}':>10s}")
    print("-" * 72)
    for name, r in results.items():
        print(f"{name:<25s} | {r['AUC']:>10.4f} | {r[f'NDCG@{args.k}']:>10.4f}")
    print("=" * 72)

    # 如果既有 baseline 又有 distilled,算增益
    if "baseline" in results and "distilled" in results:
        b, d = results["baseline"], results["distilled"]
        print("\n蒸馏相对 baseline 的增益:")
        print(f"  ΔAUC       = {d['AUC'] - b['AUC']:+.4f}")
        print(f"  ΔNDCG@{args.k:<3d} = {d[f'NDCG@{args.k}'] - b[f'NDCG@{args.k}']:+.4f}")

    print(f"\n[保存] {args.output_json}")


if __name__ == "__main__":
    main()
