"""
NLU 模块：自然语言查询 → 结构化意图。
支持两种模式：
  - rule: 规则 + 关键词匹配（基线）
  - tfidf: TF-IDF + 多标签分类（训练后使用）
"""
import json
import re
import time
from pathlib import Path

from src.config import NLU_MODE, QUERY_SAMPLES, CACHE_DIR
from src.utils.color import tag, warn

# ---- 标签池 ----
SCENES = ["running", "studying", "party", "sleeping", "commute", "workout", "dinner", "coding"]
MOODS = ["energetic", "calm", "happy", "sad", "focus", "romantic", "aggressive", "chill"]
GENRES = ["pop", "rock", "electronic", "hip-hop", "jazz", "classical", "r&b", "folk", "latin", "k-pop"]

# 中文关键词 → 标签映射（规则引擎用）
KEYWORD_MAP = {
    # scene → 场景
    "跑步": "running", "跑": "running", "运动": "running", "健身": "workout",
    "锻炼": "workout", "举铁": "workout", "撸铁": "workout",
    "学习": "studying", "看书": "studying", "写作业": "studying", "上班": "studying",
    "睡觉": "sleeping", "睡前": "sleeping", "入睡": "sleeping",
    "开车": "commute", "通勤": "commute", "地铁": "commute",
    "派对": "party", "蹦迪": "party", "聚会": "party",
    "吃饭": "dinner", "晚餐": "dinner", "烛光晚餐": "dinner",
    "编程": "coding", "写代码": "coding", "敲代码": "coding",
    # mood → 情绪
    "活力": "energetic", "提神": "energetic", "燃": "energetic", "嗨": "energetic", "激烈": "energetic",
    "轻松": "chill", "放松": "chill", "舒缓": "chill", "佛系": "chill",
    "开心": "happy", "高兴": "happy", "快乐": "happy", "欢快": "happy",
    "安静": "calm", "平静": "calm", "温柔": "calm",
    "伤感": "sad", "悲伤": "sad", "难过": "sad", "emo": "sad",
    "专注": "focus", "沉浸": "focus",
    "浪漫": "romantic", "情歌": "romantic",
    "愤怒": "aggressive", "炸": "aggressive",
    # genre → 流派（中文关键词映射）
    "电子": "electronic", "电子乐": "electronic", "电音": "electronic",
    "摇滚": "rock", "摇滚乐": "rock",
    "嘻哈": "hip-hop", "说唱": "hip-hop", "rap": "hip-hop",
    "爵士": "jazz",
    "古典": "classical", "古典乐": "classical",
    "民谣": "folk", "民歌": "folk",
    "拉丁": "latin",
    "韩语歌": "k-pop", "kpop": "k-pop",
}


class RuleNLU:
    """基于规则的 Query 理解"""

    def parse(self, text: str) -> dict:
        """从文本中提取意图和槽位"""
        slots = {
            "scene": None, "mood": None, "genre": None,
            "artist": None, "num": 3,
        }

        # 1. 提取数字（阿拉伯数字 + 中文数字）
        CN_NUM = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
                  "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
        num_match = re.search(r"(\d+|[一二两三四五六七八九十])\s*[首首歌歌曲曲子]", text)
        if not num_match:
            num_match = re.search(r"(\d+|[一二两三四五六七八九十])\s*个", text)
        if num_match:
            raw = num_match.group(1)
            slots["num"] = CN_NUM.get(raw, int(raw) if raw.isdigit() else 3)

        # 2. 关键词匹配
        for keyword, label in KEYWORD_MAP.items():
            if keyword in text:
                # 根据 label 值判断属于哪个槽位
                if label in SCENES:
                    slots["scene"] = label
                elif label in MOODS:
                    slots["mood"] = label
                elif label in GENRES:
                    slots["genre"] = label

        # 3. 直接英文标签检测（如果文本里直接有英文词）
        for genre in GENRES:
            if genre in text.lower():
                slots["genre"] = genre
        for mood in MOODS:
            if mood in text.lower():
                slots["mood"] = mood
        for scene in SCENES:
            if scene in text.lower():
                slots["scene"] = scene

        # 4. 意图：目前唯一意图是 recommend_music
        intent = "recommend_music"

        return {
            "intent": intent,
            "slots": slots,
        }


# ---- TF-IDF 版本（训练后使用）----
class TFIDFNLU:
    """TF-IDF + Logistic Regression 多标签分类"""

    def __init__(self):
        self.vectorizer = None
        self.scene_clf = None
        self.mood_clf = None
        self.genre_clf = None
        self.trained = False

    def train(self, samples_path: str = None):
        """用标注数据训练"""
        import numpy as np
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        path = samples_path or str(QUERY_SAMPLES)
        with open(path, encoding="utf-8") as f:
            samples = json.load(f)

        texts = [s["text"] for s in samples]
        scenes = [s["slots"]["scene"] for s in samples]
        moods = [s["slots"]["mood"] for s in samples]
        genres = [s["slots"]["genre"] for s in samples]

        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=500)
        X = self.vectorizer.fit_transform(texts)

        # 每个 slot 单独训练一个分类器（一对多）
        self.scene_clf = LogisticRegression(multi_class="ovr", max_iter=500)
        self.mood_clf = LogisticRegression(multi_class="ovr", max_iter=500)
        self.genre_clf = LogisticRegression(multi_class="ovr", max_iter=500)

        # 过滤掉 None 标签的样本
        scene_mask = [s is not None for s in scenes]
        if any(scene_mask):
            self.scene_clf.fit(
                X[scene_mask],
                [s for i, s in enumerate(scenes) if scene_mask[i]]
            )

        mood_mask = [s is not None for s in moods]
        if any(mood_mask):
            self.mood_clf.fit(
                X[mood_mask],
                [s for i, s in enumerate(moods) if mood_mask[i]]
            )

        genre_mask = [s is not None for s in genres]
        if any(genre_mask):
            self.genre_clf.fit(
                X[genre_mask],
                [s for i, s in enumerate(genres) if genre_mask[i]]
            )

        self.trained = True
        print(f"{tag('NLU')} TF-IDF 模型训练完成, 样本数: {len(texts)}")

    def parse(self, text: str) -> dict:
        if not self.trained:
            raise RuntimeError("TFIDFNLU 需要先调用 train()")

        X = self.vectorizer.transform([text])
        return {
            "intent": "recommend_music",
            "slots": {
                "scene": self.scene_clf.predict(X)[0] if self.scene_clf else None,
                "mood": self.mood_clf.predict(X)[0] if self.mood_clf else None,
                "genre": self.genre_clf.predict(X)[0] if self.genre_clf else None,
                "artist": None,
                "num": self._extract_num(text),
            }
        }

    def _extract_num(self, text: str) -> int:
        CN_NUM = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
                  "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
        m = re.search(r"(\d+|[一二两三四五六七八九十])\s*[首首歌首曲]", text)
        if not m:
            return 3
        raw = m.group(1)
        return CN_NUM.get(raw, int(raw) if raw.isdigit() else 3)


# ---- 统一入口 ----
_nlu_instance = None


def init_nlu():
    """初始化 NLU 模块（根据 config 选择合适的实现）"""
    global _nlu_instance
    if NLU_MODE == "rule":
        _nlu_instance = RuleNLU()
        print(f"{tag('NLU')} 使用规则模式")
    elif NLU_MODE == "tfidf":
        _nlu_instance = TFIDFNLU()
        _nlu_instance.train()
        print(f"{tag('NLU')} 使用 TF-IDF 模式")
    else:
        raise ValueError(f"未知 NLU_MODE: {NLU_MODE}")
    return _nlu_instance


def parse_query(text: str) -> dict:
    """解析用户查询，返回结构化意图 + 耗时"""
    if _nlu_instance is None:
        init_nlu()

    start = time.time()
    result = _nlu_instance.parse(text)
    latency_ms = (time.time() - start) * 1000
    result["latency_ms"] = round(latency_ms, 1)
    return result
