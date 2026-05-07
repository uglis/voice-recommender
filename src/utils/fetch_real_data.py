"""
从 GitHub 公开数据集下载真实 Spotify 歌曲数据。

数据来源: TidyTuesday Spotify Songs (CC0, 无需注册)
URL: https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-01-21/spotify_songs.csv

使用: python src/utils/fetch_real_data.py --num-songs 5000
"""

import argparse
import json
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from io import StringIO

from src.utils.color import tag

DATASET_URL = (
    "https://raw.githubusercontent.com/rfordatascience/tidytuesday/"
    "master/data/2020/2020-01-21/spotify_songs.csv"
)

# ---- 标签词典 ----
GENRES = ["pop", "rock", "electronic", "hip-hop", "jazz", "classical", "r&b", "folk", "latin", "k-pop"]
MOODS = ["energetic", "calm", "happy", "sad", "focus", "romantic", "aggressive", "chill"]
SCENES = ["running", "studying", "party", "sleeping", "commute", "workout", "dinner", "coding"]
TEMPOS = ["slow", "medium", "fast"]
AGES = ["new", "2010s", "2000s", "90s", "80s", "classic"]

# TidyTuesday playlist_genre → 我们的 GENRES
GENRE_MAP = {
    "pop": "pop",
    "rock": "rock",
    "edm": "electronic",
    "rap": "hip-hop",
    "r&b": "r&b",
    "latin": "latin",
}

# 固定投影矩阵（12 → 64），种子固定保证可复现
_rng = np.random.RandomState(42)
_PROJECTION_MATRIX = _rng.randn(12, 64).astype(np.float32)


def download_dataset(url: str = DATASET_URL) -> pd.DataFrame:
    """下载 CSV，支持断点续传（缓存）"""
    cache_path = Path(__file__).resolve().parent.parent / "data" / "cache" / "spotify_songs_raw.csv"

    if cache_path.exists():
        print(f"从缓存加载: {cache_path}")
        return pd.read_csv(cache_path)

    print(f"下载中: {url}")
    try:
        import urllib.request
        with urllib.request.urlopen(url) as resp:
            content = resp.read().decode("utf-8")
    except Exception:
        print("urllib 下载失败，尝试 requests...")
        import requests
        content = requests.get(url).text

    df = pd.read_csv(StringIO(content))

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False)
    print(f"已缓存到: {cache_path}")
    return df


def classify_mood(energy: float, valence: float) -> str:
    """energy × valence → mood"""
    if energy > 0.65:
        if valence < 0.35:      return "aggressive"
        elif valence < 0.65:    return "energetic"
        else:                   return "happy"
    elif energy > 0.35:
        if valence < 0.35:      return "sad"
        elif valence < 0.65:    return "calm"
        else:                   return "romantic"
    else:
        if valence < 0.35:      return "sad"
        elif valence < 0.65:    return "chill"
        else:                   return "focus"


def classify_scene(row: pd.Series) -> str:
    """综合音频特征 → scene"""
    energy = row["energy"]
    tempo = row["tempo"]
    acousticness = row["acousticness"]
    danceability = row["danceability"]
    instrumentalness = row["instrumentalness"]

    if energy > 0.7 and tempo > 120:
        return "running" if (tempo > 140 or energy > 0.85) else "workout"
    elif energy < 0.35 and acousticness > 0.4:
        return "coding" if instrumentalness > 0.5 else "sleeping"
    elif danceability > 0.7 and energy > 0.5:
        return "party"
    elif instrumentalness > 0.5 and energy < 0.6:
        return "coding"
    elif energy < 0.4:
        return "dinner"
    return "commute"


def classify_tempo(bpm: float) -> str:
    if bpm < 100:   return "slow"
    if bpm < 140:   return "medium"
    return "fast"


def classify_age(release_date) -> str:
    """发行日期 → age"""
    try:
        year = int(str(release_date)[:4])
    except (ValueError, TypeError):
        return "2010s"
    if year >= 2023:     return "new"
    elif year >= 2010:   return "2010s"
    elif year >= 2000:   return "2000s"
    elif year >= 1990:   return "90s"
    elif year >= 1980:   return "80s"
    return "classic"


def build_embedding(row: pd.Series) -> str:
    """
    12 维真实 Spotify 音频特征 → 64 维 embedding（固定随机投影 + L2 归一化）

    12 维:
      danceability, energy, key/12, loudness_norm, mode,
      speechiness, acousticness, instrumentalness,
      liveness, valence, tempo/200, popularity/100
    """
    raw = np.array([
        row.get("danceability", 0.5),
        row.get("energy", 0.5),
        (row.get("key", 0) or 0) / 12.0,
        max(-1.0, min(1.0, (row.get("loudness", -10) or -10) / 60.0)),
        float(row.get("mode", 1) or 1),
        row.get("speechiness", 0.05),
        row.get("acousticness", 0.3),
        row.get("instrumentalness", 0.0),
        row.get("liveness", 0.15),
        row.get("valence", 0.5),
        max(0.0, min(1.0, (row.get("tempo", 120) or 120) / 200.0)),
        (row.get("track_popularity", 50) or 50) / 100.0,
    ], dtype=np.float32)

    emb = raw @ _PROJECTION_MATRIX
    emb = emb / (np.linalg.norm(emb) + 1e-8)
    return json.dumps(emb.round(6).tolist())


def transform(df_raw: pd.DataFrame, n_songs: int = 5000) -> pd.DataFrame:
    """将 TidyTuesday 格式转换为项目 schema"""
    # 去重：每首歌只保留一行（原始数据同一首歌可能出现在多个歌单）
    df = df_raw.drop_duplicates(subset="track_id").copy()

    if len(df) > n_songs:
        df = df.sample(n_songs, random_state=42)

    print(f"转换 {len(df)} 首歌...")

    rows = []
    for i, (_, row) in enumerate(df.iterrows()):
        rows.append({
            "song_id": f"spotify_{row.get('track_id', i)}",
            "title": str(row["track_name"]),
            "artist": str(row["track_artist"]),
            "genre": GENRE_MAP.get(row.get("playlist_genre", "pop"), "pop"),
            "mood": classify_mood(row["energy"], row["valence"]),
            "tempo": classify_tempo(row["tempo"]),
            "scene": classify_scene(row),
            "age": classify_age(row.get("track_album_release_date", "")),
            "popularity": float(row.get("track_popularity", 50)),
            "duration_sec": int(row.get("duration_ms", 180000)) // 1000,
            "embedding": build_embedding(row),
        })

    return pd.DataFrame(rows)


def show_stats(df: pd.DataFrame):
    print("\n" + "=" * 60)
    print("  真实数据分布")
    print("=" * 60)
    for col in ["genre", "mood", "tempo", "scene", "age"]:
        print(f"\n  [{col}]")
        counts = df[col].value_counts()
        max_cnt = counts.max()
        for val, cnt in counts.items():
            bar = "█" * int(cnt / max_cnt * 25)
            print(f"    {val:<14s} {cnt:>5d}  {bar}")

    print(f"\n  embedding dim: {len(json.loads(df['embedding'].iloc[0]))}")
    print(f"  embedding L2 norm: {sum(x**2 for x in json.loads(df['embedding'].iloc[0]))**0.5:.6f}")

    # 展示几首真实歌名
    print(f"\n  示例歌曲:")
    for _, song in df.sample(5, random_state=1).iterrows():
        print(f"    [{song['genre']:12s}] {song['title'][:40]:40s} "
              f"| {song['artist'][:20]:20s} "
              f"mood={song['mood']:10s} scene={song['scene']}")


def main():
    parser = argparse.ArgumentParser(description="从公开数据集下载真实 Spotify 数据")
    parser.add_argument("--num-songs", type=int, default=5000, help="歌曲数")
    parser.add_argument("--output", type=str, default=None, help="输出路径")
    parser.add_argument("--no-download", action="store_true", help="使用已缓存的原始数据")
    args = parser.parse_args()

    ROOT = Path(__file__).resolve().parent.parent
    output_path = args.output or str(ROOT / "data" / "music_db" / "music_library.csv")

    # 1. 下载 / 加载原始数据
    if args.no_download:
        cache_path = ROOT / "data" / "cache" / "spotify_songs_raw.csv"
        if not cache_path.exists():
            print(f"缓存不存在: {cache_path}，请先不带 --no-download 运行一次")
            sys.exit(1)
        df_raw = pd.read_csv(cache_path)
    else:
        df_raw = download_dataset()

    print(f"原始数据: {len(df_raw)} 行, {len(df_raw.columns)} 列")
    print(f"列名: {list(df_raw.columns)[:8]}...")

    # 2. 转换
    df = transform(df_raw, args.num_songs)

    # 3. 保存
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\n{tag('OK')} 已保存: {output_path} ({len(df)} 首歌)")

    # 4. 统计
    show_stats(df)


if __name__ == "__main__":
    main()
