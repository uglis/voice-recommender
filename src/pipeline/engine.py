"""
推荐 Pipeline 主流程：
  ASR → NLU → Recall → Ranking → 最终输出
同时进行全链路延迟分析。
"""

import sys
import time
import json
from pathlib import Path
from dataclasses import dataclass, field

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.asr.recognizer import transcribe, transcribe_text
from src.nlu.parser import parse_query
from src.recall.retriever import recall
from src.ranking.ranker import rank
from src.utils.color import dim


@dataclass
class PipelineResult:
    """pipeline 完整输出"""
    query_text: str                   # 用户原始文本
    intent: str                       # 意图
    slots: dict                       # 结构化槽位
    recall_count: int                 # 召回候选数
    recall_method: str                # 召回方法
    results: list                     # 最终推荐结果
    latency_breakdown: dict           # 各阶段延迟
    total_latency_ms: float           # 端到端延迟


def run_text(text: str, top_k: int = 10) -> PipelineResult:
    """
    从文本启动推荐 pipeline（跳过 ASR，直接 NLU → Recall → Rank）。

    Args:
        text: 用户查询文本
        top_k: 最终返回结果数

    Returns:
        PipelineResult
    """
    latencies = {}

    # 1. NLU
    t0 = time.time()
    nlu_out = parse_query(text)
    top_k = nlu_out["slots"].get("num", top_k)
    latencies["nlu"] = nlu_out["latency_ms"]

    # 2. Recall
    t1 = time.time()
    recall_out = recall(nlu_out["slots"])
    latencies["recall"] = recall_out["latency_ms"]

    # 3. Ranking
    t2 = time.time()
    rank_out = rank(recall_out["candidates"], nlu_out["slots"], top_k)
    latencies["ranking"] = rank_out["latency_ms"]

    total = (time.time() - t0) * 1000

    # 构建结果列表
    results = []
    for _, song in rank_out["ranked"].iterrows():
        sid = song["song_id"]
        # 提取 Spotify track ID，生成试听链接
        spotify_url = ""
        if sid.startswith("spotify_"):
            track_id = sid.replace("spotify_", "")
            spotify_url = f"https://open.spotify.com/track/{track_id}"

        results.append({
            "song_id": sid,
            "title": str(song.get("title", "")),
            "artist": str(song.get("artist", "")),
            "genre": song["genre"],
            "scene": song["scene"],
            "mood": song["mood"],
            "popularity": float(song["popularity"]),
            "score": round(float(song.get("rank_score", 0)), 4),
            "spotify_url": spotify_url,
        })

    return PipelineResult(
        query_text=text,
        intent=nlu_out["intent"],
        slots=nlu_out["slots"],
        recall_count=len(recall_out["candidates"]),
        recall_method=recall_out["meta"]["method"],
        results=results,
        latency_breakdown=latencies,
        total_latency_ms=round(total, 1),
    )


def run_audio(audio_path: str, top_k: int = 10) -> PipelineResult:
    """
    从音频文件启动完整 pipeline（ASR → NLU → Recall → Rank）。

    Args:
        audio_path: 音频文件路径
        top_k: 最终返回结果数

    Returns:
        PipelineResult
    """
    latencies = {}
    t_start = time.time()

    # 1. ASR
    asr_out = transcribe(audio_path)
    latencies["asr"] = asr_out["latency_ms"]
    text = asr_out["text"]

    # 2-4. 复用文本 pipeline
    result = run_text(text, top_k)
    result.total_latency_ms = round((time.time() - t_start) * 1000, 1)

    # 合并延迟
    latencies.update(result.latency_breakdown)
    result.latency_breakdown = latencies

    return result


def run_pipeline(input_source: str, top_k: int = 10, is_audio: bool = False) -> PipelineResult:
    """
    统一入口。

    Args:
        input_source: 查询文本 / 音频路径
        top_k: 最终结果数
        is_audio: 是否为音频文件

    Returns:
        PipelineResult
    """
    if is_audio:
        return run_audio(input_source, top_k)
    else:
        return run_text(input_source, top_k)


def pretty_print(result: PipelineResult):
    """格式化输出"""
    print("=" * 70)
    print(f"  语音推荐系统 Pipeline")
    print("=" * 70)
    print(f"  Query:  \"{result.query_text}\"")
    print(f"  Intent: {result.intent}")
    print(f"  Slots:  {result.slots}")
    print(f"  Recall: {result.recall_method} ({result.recall_count} candidates)")
    print("-" * 70)
    print(f"  Top-{len(result.results)} 推荐结果:")
    for i, item in enumerate(result.results, 1):
        title = item.get("title", "")[:30]
        artist = item.get("artist", "")[:20]
        url = item.get("spotify_url", "")
        print(f"  {i:2d}. {title:30s} | {artist:20s} "
              f"| {item['genre']:10s} | {item['mood']:10s} | score={item['score']:.4f}")
        if url:
            print(f"      > {url}")
    print("-" * 70)
    print(f"  Latency breakdown:")
    for stage, lat in result.latency_breakdown.items():
        print(f"    {stage:10s}: {lat:8.1f} ms")
    print(f"    {'TOTAL':10s}: {result.total_latency_ms:8.1f} ms")
    print("=" * 60)


if __name__ == "__main__":
    queries = [
        "推荐5首适合跑步的歌",
        "来3首安静的jazz",
        "适合学习的音乐",
    ]
    for q in queries:
        result = run_pipeline(q, top_k=5)
        pretty_print(result)
        print()
