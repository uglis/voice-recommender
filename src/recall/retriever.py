"""
召回模块：从音乐库中快速筛选候选集。
支持两种召回策略（通过 config 切换）：
  - tag:   基于标签匹配（genre / mood / scene / tempo）
  - vec:   向量召回（embedding cosine 相似度 + FAISS ANN）
"""

import json
import time
import numpy as np
import pandas as pd
from pathlib import Path

from src import config
from src.utils.color import tag

# 音乐库缓存（单例）
_music_df: pd.DataFrame = None
_faiss_index = None


def _load_music():
    """加载音乐库"""
    global _music_df
    if _music_df is None:
        _music_df = pd.read_csv(config.MUSIC_CSV)
        print(f"{tag('Rec')} 音乐库已加载: {len(_music_df)} 首")
    return _music_df


# ============================================
#  方法1：标签召回
# ============================================
class TagRetriever:
    """
    标签匹配召回。
    策略：精确匹配 + 模糊降级，保证召回量。
    """

    def __init__(self):
        self.df = _load_music()

    def retrieve(self, slots: dict, top_k: int = None) -> pd.DataFrame:
        """
        slots: {"scene": "running", "mood": "energetic", ...}
        """
        if top_k is None:
            top_k = config.RECALL_TOP_K
        candidates = self.df
        used_filters = []  # 记录用了哪些过滤条件

        # 逐步过滤（从最精准的标签开始）
        rules = [
            ("artist", slots.get("artist")),
            ("genre", slots.get("genre")),
            ("scene", slots.get("scene")),
            ("mood", slots.get("mood")),
        ]

        for col, val in rules:
            if val:
                filtered = candidates[candidates[col] == val]
                if len(filtered) > 0:
                    candidates = filtered
                    used_filters.append(f"{col}={val}")

        # 如果候选太少（< top_k），放宽条件：保留最新过滤前的候选集
        if len(candidates) < top_k:
            # 降级策略：去掉最后一个过滤条件
            for col, val in reversed(rules):
                if val and len(candidates) < top_k:
                    # 用 df 中该列不等于 val 的行来补充
                    extra = self.df[self.df[col] != val]
                    if len(candidates) + len(extra) > top_k:
                        needed = top_k - len(candidates)
                        candidates = pd.concat([candidates, extra.sample(needed, random_state=42)])
                    else:
                        candidates = pd.concat([candidates, extra])
                    break

        # 截断到 top_k，按热度排序
        result = candidates.nlargest(top_k, "popularity").head(top_k)
        return result, {"method": "tag", "filters": used_filters}


# ============================================
#  方法2：向量召回（DSSM 概念 + FAISS）
# ============================================
class VectorRetriever:
    """
    向量召回。
    将 query slots 编码为 query embedding，用 cosine 相似度 + FAISS 做 ANN 检索。
    核心概念对应：Deep Structured Semantic Model (DSSM)
    """

    def __init__(self, dim: int = None):
        self.dim = dim or config.EMBEDDING_DIM
        self.df = _load_music()
        self._build_index()

    def _build_index(self):
        """构建 FAISS 索引"""
        import faiss

        # 从 CSV 提取 embedding 列
        embs = np.array(self.df["embedding"].apply(json.loads).tolist(), dtype=np.float32)
        # L2 归一化 → cosine 相似度等价于内积
        faiss.normalize_L2(embs)

        self._index = faiss.IndexFlatIP(self.dim)  # Inner Product (等价 cosine)
        self._index.add(embs)
        self._song_ids = self.df["song_id"].tolist()
        print(f"{tag('Rec')} FAISS 索引构建完成: {self._index.ntotal} 个向量")

    def _slots_to_embedding(self, slots: dict) -> np.ndarray:
        """
        将结构化 slots 编码为 query embedding。

        核心思路：根据 slots（scene/mood/genre）推导「理想音频特征」→ 投影到
        与歌曲 embedding 相同的 64 维空间。这样 "跑步" 的 query 会自然靠近
        高能量+高 BPM 的歌，"安静放松" 则靠近低能量+高原声的歌。
        """
        # ---- Step 1: slots → 12 维理想音频特征 ----
        # 默认值
        feats = {
            "danceability": 0.5, "energy": 0.5, "key": 6.0, "loudness": -10.0,
            "mode": 1.0, "speechiness": 0.05, "acousticness": 0.3,
            "instrumentalness": 0.0, "liveness": 0.15, "valence": 0.5,
            "tempo": 120.0, "popularity": 60.0,
        }

        # scene → 音频特征修正
        scene_profile = {
            "running":   {"energy": 0.9, "tempo": 160, "acousticness": 0.05, "valence": 0.6},
            "workout":   {"energy": 0.85, "tempo": 135, "acousticness": 0.1, "valence": 0.6},
            "party":     {"energy": 0.8, "tempo": 128, "danceability": 0.9, "acousticness": 0.1, "valence": 0.7},
            "studying":  {"energy": 0.25, "tempo": 80, "acousticness": 0.7, "instrumentalness": 0.6, "valence": 0.4},
            "sleeping":  {"energy": 0.1, "tempo": 60, "acousticness": 0.9, "instrumentalness": 0.7, "valence": 0.3},
            "coding":    {"energy": 0.3, "tempo": 95, "acousticness": 0.5, "instrumentalness": 0.7, "valence": 0.45},
            "dinner":    {"energy": 0.3, "tempo": 90, "acousticness": 0.6, "instrumentalness": 0.4, "valence": 0.5},
            "commute":   {"energy": 0.55, "tempo": 115, "acousticness": 0.3, "valence": 0.5},
        }
        if slots.get("scene") and slots["scene"] in scene_profile:
            feats.update(scene_profile[slots["scene"]])

        # mood → 音频特征修正
        mood_profile = {
            "energetic":   {"energy": 0.9, "valence": 0.55},
            "calm":        {"energy": 0.25, "valence": 0.5},
            "happy":       {"energy": 0.7, "valence": 0.85},
            "sad":         {"energy": 0.25, "valence": 0.15},
            "focus":       {"energy": 0.35, "valence": 0.4},
            "romantic":    {"energy": 0.45, "valence": 0.8},
            "aggressive":  {"energy": 0.9, "valence": 0.15},
            "chill":       {"energy": 0.2, "valence": 0.55},
        }
        if slots.get("mood") and slots["mood"] in mood_profile:
            feats.update(mood_profile[slots["mood"]])

        # genre → 音频特征修正
        genre_profile = {
            "electronic":  {"energy": 0.85, "acousticness": 0.05, "instrumentalness": 0.6},
            "rock":        {"energy": 0.8, "acousticness": 0.05, "instrumentalness": 0.1},
            "hip-hop":     {"energy": 0.65, "acousticness": 0.1, "speechiness": 0.3},
            "jazz":        {"energy": 0.3, "acousticness": 0.8, "instrumentalness": 0.7},
            "classical":   {"energy": 0.2, "acousticness": 0.95, "instrumentalness": 0.9},
            "pop":         {"energy": 0.65, "acousticness": 0.2, "valence": 0.6},
            "r&b":         {"energy": 0.5, "acousticness": 0.25, "valence": 0.6},
            "folk":        {"energy": 0.35, "acousticness": 0.8, "instrumentalness": 0.2},
            "latin":       {"energy": 0.7, "acousticness": 0.15, "danceability": 0.8},
            "k-pop":       {"energy": 0.75, "acousticness": 0.1, "valence": 0.7},
        }
        if slots.get("genre") and slots["genre"] in genre_profile:
            feats.update(genre_profile[slots["genre"]])

        # ---- Step 2: 12 维特征 → 归一化 → 项目 schema 的 12 维向量 ----
        raw = np.array([
            feats["danceability"],
            feats["energy"],
            feats["key"] / 12.0,
            max(-1.0, min(1.0, feats["loudness"] / 60.0)),
            float(feats["mode"]),
            feats["speechiness"],
            feats["acousticness"],
            feats["instrumentalness"],
            feats["liveness"],
            feats["valence"],
            max(0.0, min(1.0, feats["tempo"] / 200.0)),
            feats["popularity"] / 100.0,
        ], dtype=np.float32)

        # ---- Step 3: 通过固定投影矩阵映射到 64 维（与歌曲 embedding 同空间）----
        # 使用与 fetch_real_data.py 相同的种子和矩阵，保证空间一致
        rng = np.random.RandomState(42)
        proj = rng.randn(12, self.dim).astype(np.float32)

        emb = raw @ proj
        emb = emb / (np.linalg.norm(emb) + 1e-8)
        return emb

    def retrieve(self, slots: dict, top_k: int = None) -> pd.DataFrame:
        if top_k is None:
            top_k = config.RECALL_TOP_K
        query_emb = self._slots_to_embedding(slots).reshape(1, -1)

        # FAISS 检索
        scores, indices = self._index.search(query_emb, top_k)

        result_ids = [self._song_ids[i] for i in indices[0] if i >= 0]
        result = self.df[self.df["song_id"].isin(result_ids)].copy()
        result["score"] = scores[0][:len(result)]

        return result, {
            "method": "vector",
            "top_similarity": round(float(scores[0][0]), 4),
        }


# ============================================
#  统一入口
# ============================================
_retriever = None


def init_retriever():
    global _retriever
    if config.RECALL_MODE == "tag":
        _retriever = TagRetriever()
    elif config.RECALL_MODE == "vec":
        _retriever = VectorRetriever()
    else:
        raise ValueError(f"未知 RECALL_MODE: {config.RECALL_MODE}")
    print(f"{tag('Rec')} 使用召回策略: {config.RECALL_MODE}")
    return _retriever


def recall(slots: dict, top_k: int = None) -> dict:
    if top_k is None:
        top_k = config.RECALL_TOP_K
    """
    召回入口。

    Args:
        slots: NLU 输出的 slots
        top_k: 召回候选数

    Returns:
        {"candidates": DataFrame, "meta": dict, "latency_ms": float}
    """
    if _retriever is None:
        init_retriever()

    start = time.time()
    candidates, meta = _retriever.retrieve(slots, top_k)
    latency_ms = (time.time() - start) * 1000

    return {
        "candidates": candidates,
        "meta": meta,
        "latency_ms": round(latency_ms, 1),
    }
