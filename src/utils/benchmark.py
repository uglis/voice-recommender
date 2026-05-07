"""
性能基准测试：延迟分析 / QPS 压测 / 模型对比。
运行: python src/utils/benchmark.py
"""

import sys
import json
import time
import numpy as np
import pandas as pd
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src import config
from src.pipeline.engine import run_pipeline, PipelineResult


def load_test_queries(n=20):
    """加载测试查询"""
    with open(config.QUERY_SAMPLES, encoding="utf-8") as f:
        samples = json.load(f)
    return [s["text"] for s in samples[:n]]


# ============================================
#  1. 延迟分析
# ============================================
def latency_breakdown(queries):
    """
    逐阶段延迟统计。
    输出每个 pipeline 阶段的 p50 / p99 / mean 延迟。
    """
    all_latencies = []

    for q in queries:
        # 重新初始化以确保每次独立测量
        import src.nlu.parser as nlu_mod
        import src.recall.retriever as rec_mod
        import src.ranking.ranker as rk_mod
        nlu_mod._nlu_instance = None
        rec_mod._retriever = None
        rk_mod._ranker = None

        result = run_pipeline(q, top_k=10)
        all_latencies.append(result.latency_breakdown)

    # 统计
    stages = list(all_latencies[0].keys())
    stats = {}
    for stage in stages:
        vals = [l[stage] for l in all_latencies]
        stats[stage] = {
            "mean": round(np.mean(vals), 2),
            "p50": round(np.percentile(vals, 50), 2),
            "p99": round(np.percentile(vals, 99), 2),
            "min": round(np.min(vals), 2),
            "max": round(np.max(vals), 2),
        }

    return stats


def print_latency_stats(stats):
    print("\n" + "=" * 70)
    print("  延迟分析（逐阶段）")
    print("=" * 70)
    print(f"  {'Stage':<12s} {'Mean':>8s} {'P50':>8s} {'P99':>8s} {'Min':>8s} {'Max':>8s}")
    print("-" * 70)
    for stage, s in stats.items():
        print(f"  {stage:<12s} {s['mean']:>7.1f}ms {s['p50']:>7.1f}ms "
              f"{s['p99']:>7.1f}ms {s['min']:>7.1f}ms {s['max']:>7.1f}ms")


# ============================================
#  2. QPS 压测
# ============================================
def qps_benchmark(queries, concurrency_levels=[1, 5, 10, 20]):
    """
    模拟并发请求，测量 QPS 和延迟变化。

    核心问题：QPS 上去为什么延迟变大？
      → 线程调度开销 + GIL + 内存带宽竞争
    """
    print("\n" + "=" * 70)
    print("  QPS 压测（并发请求模拟）")
    print("=" * 70)
    print(f"  {'Concurrency':>12s} {'Total time':>12s} {'QPS':>8s} {'Mean latency':>14s}")
    print("-" * 70)

    for n_workers in concurrency_levels:
        repeated = queries * max(1, n_workers // len(queries) + 1)
        tasks = repeated[:n_workers * 3]  # 每个并发级别测 3 轮

        start = time.time()
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            futures = [ex.submit(run_pipeline, q, 5) for q in tasks]
            for f in as_completed(futures):
                _ = f.result()
        total_time = time.time() - start

        n_requests = len(tasks)
        qps = n_requests / total_time
        mean_latency = total_time / n_requests * 1000

        print(f"  {n_workers:>12d} {total_time:>11.2f}s {qps:>7.1f} {mean_latency:>13.1f}ms")


# ============================================
#  3. Embedding 维度对比（召回阶段）
# ============================================
def embedding_dim_comparison(dims=[32, 64, 128, 256]):
    """
    对比不同 embedding 维度对召回延迟的影响。
    """
    import faiss
    from src.recall.retriever import _load_music, VectorRetriever
    import src.recall.retriever as rec_mod

    print("\n" + "=" * 70)
    print("  Embedding 维度对比（召回阶段）")
    print("=" * 70)
    print(f"  {'Dim':>6s} {'Build time':>12s} {'Search time':>12s} {'Index size':>10s}")
    print("-" * 70)

    df = _load_music()
    for dim in dims:
        # 模拟该维度的 embedding
        embs = np.random.randn(len(df), dim).astype(np.float32)
        faiss.normalize_L2(embs)

        # 索引构建时间
        t0 = time.time()
        idx = faiss.IndexFlatIP(dim)
        idx.add(embs)
        build_time = (time.time() - t0) * 1000

        # 搜索时间
        query = np.random.randn(1, dim).astype(np.float32)
        faiss.normalize_L2(query)
        t0 = time.time()
        for _ in range(100):
            idx.search(query, 200)
        search_time = (time.time() - t0) * 1000 / 100

        idx_size = idx.ntotal * dim * 4 / (1024 * 1024)  # MB

        print(f"  {dim:>6d} {build_time:>11.1f}ms {search_time:>11.2f}ms {idx_size:>9.1f}MB")


# ============================================
#  4. 召回策略对比
# ============================================
def recall_comparison(queries):
    """
    对比标签召回 vs 向量召回。
    指标：覆盖率、延迟、去重率
    """
    import src.recall.retriever as rec_mod
    import src.nlu.parser as nlu_mod
    from src.nlu.parser import parse_query

    print("\n" + "=" * 70)
    print("  召回策略对比: Tag vs Vector")
    print("=" * 70)
    print(f"  {'Method':<10s} {'Mean latency':>14s} {'Candidates':>12s}")
    print("-" * 70)

    for mode in ["tag", "vec"]:
        config.RECALL_MODE = mode
        rec_mod._retriever = None

        latencies = []
        cand_counts = []
        for q in queries:
            slots = parse_query(q)["slots"]
            t0 = time.time()
            out = rec_mod.recall(slots, top_k=200)
            latencies.append((time.time() - t0) * 1000)
            cand_counts.append(len(out["candidates"]))

        print(f"  {mode:<10s} {np.mean(latencies):>13.1f}ms {np.mean(cand_counts):>11.0f}")


# ============================================
#  5. 排序模型对比
# ============================================
def ranking_comparison(queries):
    """
    对比 LR vs FM 排序。

    评估指标：
    - 排序一致性 (overlap@K)
    - 训练时间
    - 推理时间
    """
    import src.ranking.ranker as rk_mod
    import src.recall.retriever as rec_mod
    import src.nlu.parser as nlu_mod

    print("\n" + "=" * 70)
    print("  排序模型对比: LR vs FM")
    print("=" * 70)
    print(f"  {'Model':<8s} {'Train time':>12s} {'Predict time':>14s} {'Model size':>12s}")
    print("-" * 70)

    # 准备召回数据
    q = queries[0]
    nlu_mod._nlu_instance = None
    slots = nlu_mod.parse_query(q)["slots"]

    config.RECALL_MODE = "vec"
    rec_mod._retriever = None
    rec_mod.init_retriever()
    candidates, _ = rec_mod._retriever.retrieve(slots, top_k=200)

    for mode in ["lr", "fm"]:
        config.RANKING_MODE = mode
        rk_mod._ranker = None

        # 训练
        t0 = time.time()
        rk_mod.init_ranker(candidates, slots)
        train_time = (time.time() - t0) * 1000

        # 推理
        t0 = time.time()
        for _ in range(50):
            rk_mod._ranker.predict(candidates, slots)
        pred_time = (time.time() - t0) * 1000 / 50

        # 模型大小估计
        if hasattr(rk_mod._ranker, 'V'):
            n_params = rk_mod._ranker.V.size + rk_mod._ranker.w.size + 1
        else:
            n_params = rk_mod._ranker.model.coef_.size if rk_mod._ranker.trained else 0

        print(f"  {mode:<8s} {train_time:>11.1f}ms {pred_time:>13.2f}ms {n_params:>12d}")


# ============================================
#  Main
# ============================================
if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")

    queries = load_test_queries(20)

    # 1. 延迟分析
    stats = latency_breakdown(queries[:10])
    print_latency_stats(stats)

    # 2. QPS 压测
    qps_benchmark(queries[:5], concurrency_levels=[1, 5, 10, 20])

    # 3. Embedding 维度对比
    embedding_dim_comparison([32, 64, 128, 256])

    # 4. 召回策略对比
    recall_comparison(queries[:10])

    # 5. 排序模型对比
    ranking_comparison(queries)

    print("\n" + "=" * 70)
    print("  Benchmark 完成")
    print("=" * 70)
