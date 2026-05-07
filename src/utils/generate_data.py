"""
造数据脚本：生成音乐库 + 样本用户查询。
运行: python src/utils/generate_data.py
"""
import json
import random
import numpy as np
import pandas as pd
from pathlib import Path

from src.utils.color import tag

# 固定随机种子，保证实验可复现
random.seed(42)
np.random.seed(42)

ROOT = Path(__file__).resolve().parent.parent
MUSIC_DB_DIR = ROOT / "data" / "music_db"
MUSIC_CSV = MUSIC_DB_DIR / "music_library.csv"
QUERY_SAMPLES = ROOT / "data" / "query_samples.json"

# --- 标签池 ---
GENRES = ["pop", "rock", "electronic", "hip-hop", "jazz", "classical", "r&b", "folk", "latin", "k-pop"]
MOODS = ["energetic", "calm", "happy", "sad", "focus", "romantic", "aggressive", "chill"]
SCENES = ["running", "studying", "party", "sleeping", "commute", "workout", "dinner", "coding"]
TEMPOS = ["slow", "medium", "fast"]
AGES = ["new", "2010s", "2000s", "90s", "80s", "classic"]


def generate_music_library(n_songs=5000):
    """生成模拟音乐库，每首歌有特征标签"""
    songs = []
    for i in range(n_songs):
        song = {
            "song_id": f"song_{i:05d}",
            "title": f"song_{i}",
            "artist": f"artist_{random.randint(0, 200)}",
            "genre": random.choice(GENRES),
            "mood": random.choice(MOODS),
            "tempo": random.choice(TEMPOS),
            "scene": random.choice(SCENES),
            "age": random.choice(AGES),
            # 模拟热度 (0-100)
            "popularity": round(random.uniform(0, 100), 1),
            # 模拟歌曲时长 (秒)
            "duration_sec": random.randint(120, 360),
            # 随机 embedding (后续向量召回用，实际项目中会从模型产出)
            "embedding": np.random.randn(64).round(4).tolist(),
        }
        songs.append(song)

    df = pd.DataFrame(songs)
    MUSIC_DB_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(MUSIC_CSV, index=False)
    print(f"{tag('OK')} 音乐库已保存: {MUSIC_CSV} ({n_songs} 首歌)")
    return df


def generate_query_samples(n=30):
    """生成样本用户语音查询 + 对应的结构化标注"""
    templates = [
        ("帮我推荐{num}首适合{scene}的歌", "recommend_music"),
        ("来{num}首{scene}听的音乐", "recommend_music"),
        ("有什么适合{scene}的歌吗推荐{num}首", "recommend_music"),
        ("想要{num}首{mood}一点的{genre}", "recommend_music"),
        ("推荐{num}首{artist}的歌", "recommend_music"),
        ("给我放{num}首{genre}", "recommend_music"),
        ("放点{scene}的歌", "recommend_music"),
    ]

    queries = []
    for i in range(n):
        tpl_text, intent = random.choice(templates)
        scene = random.choice(SCENES)
        mood = random.choice(MOODS)
        genre = random.choice(GENRES)
        artist = f"artist_{random.randint(0, 200)}"
        num = random.choice([1, 3, 5, 10])

        text = tpl_text.format(num=num, scene=scene, mood=mood, genre=genre, artist=artist)

        # 手工标注的结构化意图（用于训练/评估 NLU 模块）
        queries.append({
            "id": i,
            "text": text,
            "intent": intent,
            "slots": {
                "scene": scene if "scene" in tpl_text else None,
                "mood": mood if "mood" in tpl_text else None,
                "genre": genre if "genre" in tpl_text else None,
                "artist": artist if "artist" in tpl_text else None,
                "num": num,
            }
        })

    QUERY_SAMPLES.parent.mkdir(parents=True, exist_ok=True)
    with open(QUERY_SAMPLES, "w", encoding="utf-8") as f:
        json.dump(queries, f, ensure_ascii=False, indent=2)
    print(f"{tag('OK')} 查询样本已保存: {QUERY_SAMPLES} ({n} 条)")
    return queries


if __name__ == "__main__":
    df = generate_music_library(5000)
    queries = generate_query_samples(30)

    print("\n===== 数据概览 =====")
    print(f"音乐库: {len(df)} 首, 特征列: {list(df.columns)}")
    print(f"\n样本查询 (前5条):")
    for q in queries[:5]:
        print(f"  [{q['id']}] {q['text']}")
        print(f"       → intent={q['intent']}, slots={q['slots']}")
