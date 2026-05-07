"""
排序模块：将召回候选集重新排序，输出 Top-K 结果。
支持 LR（基线）和 FM（Factorization Machines，进阶）。

特征工程：
  - 用户特征：从 query slots 编码（场景/情绪/流派偏好）
  - 物品特征：genre, mood, tempo, popularity, duration, age
  - 交叉特征（FM 自动学习）：scene × genre, mood × tempo 等
"""

import time
import numpy as np
import pandas as pd
from pathlib import Path

from src import config
from src.utils.color import tag, warn

# 标签编码表
SCENES = ["running", "studying", "party", "sleeping", "commute", "workout", "dinner", "coding"]
MOODS = ["energetic", "calm", "happy", "sad", "focus", "romantic", "aggressive", "chill"]
GENRES = ["pop", "rock", "electronic", "hip-hop", "jazz", "classical", "r&b", "folk", "latin", "k-pop"]
TEMPOS = ["slow", "medium", "fast"]
AGES = ["new", "2010s", "2000s", "90s", "80s", "classic"]


def encode_label(val, vocab):
    """one-hot 编码一个标签"""
    if val is None:
        return [0] * len(vocab)
    return [1 if v == val else 0 for v in vocab]


def build_features(candidates: pd.DataFrame, slots: dict) -> np.ndarray:
    """
    为候选集构建特征矩阵。

    返回: (n_candidates, n_features) numpy array
    """
    features = []

    for _, song in candidates.iterrows():
        feat = []

        # ---- 用户侧特征（来自 query） ----
        feat.extend(encode_label(slots.get("scene"), SCENES))    # 8 dims
        feat.extend(encode_label(slots.get("mood"), MOODS))      # 8 dims
        feat.extend(encode_label(slots.get("genre"), GENRES))    # 10 dims

        # ---- 物品侧特征 ----
        feat.extend(encode_label(song["genre"], GENRES))         # 10 dims
        feat.extend(encode_label(song["mood"], MOODS))           # 8 dims
        feat.extend(encode_label(song["tempo"], TEMPOS))         # 3 dims
        feat.extend(encode_label(song["scene"], SCENES))         # 8 dims
        feat.extend(encode_label(song["age"], AGES))             # 6 dims
        feat.append(song["popularity"] / 100.0)                   # 1 dim (归一化)
        feat.append(song["duration_sec"] / 600.0)                 # 1 dim (归一化)

        # ---- 手工交叉特征（LR 用） ----
        # scene 匹配：query scene == song scene
        feat.append(1.0 if slots.get("scene") and slots["scene"] == song["scene"] else 0.0)
        # mood 匹配
        feat.append(1.0 if slots.get("mood") and slots["mood"] == song["mood"] else 0.0)
        # genre 匹配
        feat.append(1.0 if slots.get("genre") and slots["genre"] == song["genre"] else 0.0)

        features.append(feat)

    return np.array(features, dtype=np.float32)


def simulate_labels(candidates: pd.DataFrame, slots: dict) -> np.ndarray:
    """
    模拟点击标签（用于训练/评估）。
    评分公式 = 标签匹配度 + 热度加成 + 噪声
    """
    scores = np.zeros(len(candidates))
    for i, (_, song) in enumerate(candidates.iterrows()):
        score = 0.0
        if slots.get("scene") and song["scene"] == slots["scene"]:
            score += 3.0
        if slots.get("mood") and song["mood"] == slots["mood"]:
            score += 2.0
        if slots.get("genre") and song["genre"] == slots["genre"]:
            score += 2.0
        if slots.get("artist") and song["artist"] == slots["artist"]:
            score += 5.0
        score += song["popularity"] / 50.0  # 热度
        score += np.random.randn() * 1.0     # 噪声

        scores[i] = score
    return scores


# ============================================
#  方法1：Logistic Regression 排序
# ============================================
class LRRanker:
    """逻辑回归排序器"""

    def __init__(self):
        self.model = None
        self.trained = False

    def train(self, candidates: pd.DataFrame, slots: dict):
        """训练 LR 模型"""
        from sklearn.linear_model import LogisticRegression

        X = build_features(candidates, slots)
        scores = simulate_labels(candidates, slots)
        threshold = np.percentile(scores, 70)
        y = (scores > threshold).astype(int)

        if len(np.unique(y)) < 2:
            self.model = None
            self.trained = True
            return

        # 特征全是 0/1 one-hot + 少量归一化浮点数，不需要 Scaler
        # 用更强的 C 参数（正则化更弱=模型更有区分度）配合 liblinear
        self.model = LogisticRegression(
            max_iter=2000, C=10.0, solver="liblinear", penalty="l2"
        )
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            self.model.fit(X, y)
        self.trained = True

    def predict(self, candidates: pd.DataFrame, slots: dict) -> np.ndarray:
        """返回每个候选的排序分数"""
        X = build_features(candidates, slots)
        if self.model is None:
            return np.ones(len(X)) * 0.5
        # liblinear 内部 matmul 可能触发 overflow 警告，数值结果仍然正确
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            return self.model.predict_proba(X)[:, 1]


# ============================================
#  方法2：Factorization Machines（PyTorch 实现）
# ============================================
class FMRanker:
    """
    Factorization Machines 排序器。

    FM 核心公式：
      y = w0 + Σ w_i x_i + Σ Σ <v_i, v_j> x_i x_j

    即：线性项 + 二阶特征交互（自动学习特征交叉，不需要手工设计）
    """

    def __init__(self, k=16, lr=0.005, epochs=50):
        self.k = k          # 隐向量维度
        self.lr = lr
        self.epochs = epochs
        self.w0 = 0.0
        self.w = None
        self.V = None       # (n_features, k)
        self.trained = False

    def _init_params(self, n_features):
        self.w0 = 0.0
        self.w = np.zeros(n_features, dtype=np.float32)
        self.V = np.random.normal(0, 0.01, (n_features, self.k)).astype(np.float32)

    def _predict_batch(self, X):
        """FM 前向传播"""
        linear = self.w0 + X @ self.w                       # 一阶项
        interaction = 0.5 * np.sum(                          # 二阶交叉
            (X @ self.V) ** 2 - (X ** 2) @ (self.V ** 2),
            axis=1
        )
        return linear + interaction

    def train(self, candidates: pd.DataFrame, slots: dict):
        """训练 FM 模型（SGD）"""
        X = build_features(candidates, slots).astype(np.float32)
        # 特征已是 0/1，不需要 Scaler

        scores = simulate_labels(candidates, slots)
        y = (scores - scores.mean()) / (scores.std() + 1e-8)

        n_samples, n_features = X.shape
        self._init_params(n_features)

        for epoch in range(self.epochs):
            indices = np.random.permutation(n_samples)
            total_loss = 0
            for idx in indices:
                xi = X[idx]
                yi = y[idx]

                with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                    # 预测
                    xv = xi @ self.V
                    pred = self.w0 + xi @ self.w + 0.5 * np.sum(xv ** 2 - (xi ** 2) @ (self.V ** 2))
                    error = pred - yi

                    # 梯度裁剪
                    error = np.clip(error, -5.0, 5.0)

                    # 梯度更新
                    self.w0 -= self.lr * error
                    self.w -= self.lr * error * xi
                    self.V -= self.lr * error * (
                        np.outer(xi, xv) - np.diag(xi) @ self.V
                    )

                total_loss += error ** 2

            if epoch % 10 == 0:
                avg_loss = total_loss / n_samples
                print(f"  {tag('FM')} epoch {epoch}/{self.epochs}, loss={avg_loss:.4f}")

        self.trained = True

    def predict(self, candidates: pd.DataFrame, slots: dict) -> np.ndarray:
        """返回每个候选的排序分数"""
        X = build_features(candidates, slots).astype(np.float32)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            return self._predict_batch(X)


# ============================================
#  统一入口
# ============================================
_ranker = None


def init_ranker(candidates: pd.DataFrame = None, slots: dict = None):
    """
    初始化排序器。
    如果没有训练数据，自动用给定的 candidates + slots 训练。
    """
    global _ranker

    if config.RANKING_MODE == "lr":
        _ranker = LRRanker()
    elif config.RANKING_MODE == "fm":
        _ranker = FMRanker(k=16, lr=0.005, epochs=50)
    else:
        raise ValueError(f"未知 RANKING_MODE: {config.RANKING_MODE}")

    print(f"{tag('Rank')} 使用排序模型: {config.RANKING_MODE}")

    # 立即训练
    if candidates is not None and slots is not None:
        print(f"{tag('Rank')} 训练中...")
        start = time.time()
        _ranker.train(candidates, slots)
        train_time = (time.time() - start) * 1000
        print(f"{tag('Rank')} 训练完成, {train_time:.0f}ms")
    else:
        print(f"{warn('[Rank] 警告: 未提供训练数据，skip 训练')}")

    return _ranker


def rank(candidates: pd.DataFrame, slots: dict, top_k: int = None) -> dict:
    """
    排序入口。

    Args:
        candidates: 召回候选集 DataFrame
        slots: NLU 输出的结构
        top_k: 返回前 K 个

    Returns:
        {"ranked": DataFrame, "meta": dict, "latency_ms": float}
    """
    if top_k is None:
        top_k = config.RANK_TOP_K

    if _ranker is None:
        init_ranker(candidates, slots)

    start = time.time()

    scores = _ranker.predict(candidates, slots)
    result = candidates.copy()
    result["rank_score"] = scores
    result = result.nlargest(top_k, "rank_score")

    latency_ms = (time.time() - start) * 1000

    return {
        "ranked": result,
        "meta": {
            "method": config.RANKING_MODE,
            "top_score": round(float(scores.max()), 4) if len(scores) else 0,
        },
        "latency_ms": round(latency_ms, 1),
    }
