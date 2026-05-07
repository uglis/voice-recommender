"""
从 Spotify API 拉取真实音乐数据，替代随机生成的数据。

使用方法：
  1. 注册 Spotify Developer: https://developer.spotify.com/dashboard
  2. 创建 App，拿到 client_id 和 client_secret
  3. 设置环境变量:
     export SPOTIFY_CLIENT_ID="your_id"
     export SPOTIFY_CLIENT_SECRET="your_secret"
  4. 运行: python src/utils/fetch_spotify.py --num-songs 5000

Spotify 音频特征 → 我们的 schema 映射：
  - mood: energy × valence 二维决策矩阵
  - tempo: BPM 分桶 (slow / medium / fast)
  - scene: 综合 danceability + energy + acousticness + tempo
  - genre: 艺术家流派 → 映射到我们的 GENRES 词典
  - embedding: 12 维真实特征 → 64 维（固定随机投影 + L2 归一化）
"""

import os
import json
import time
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

import spotipy
from spotipy.oauth2 import SpotifyClientCredentials

from src.utils.color import tag, warn

# ---- 标签词典（必须与 ranker.py / generate_data.py 一致） ----
GENRES = ["pop", "rock", "electronic", "hip-hop", "jazz", "classical", "r&b", "folk", "latin", "k-pop"]
MOODS = ["energetic", "calm", "happy", "sad", "focus", "romantic", "aggressive", "chill"]
SCENES = ["running", "studying", "party", "sleeping", "commute", "workout", "dinner", "coding"]
TEMPOS = ["slow", "medium", "fast"]
AGES = ["new", "2010s", "2000s", "90s", "80s", "classic"]

# Spotify 搜索关键词 → 我们的 genre
GENRE_SEARCH_QUERIES = {
    "pop": "pop hits",
    "rock": "rock classics",
    "electronic": "electronic dance",
    "hip-hop": "hip hop beats",
    "jazz": "jazz essentials",
    "classical": "classical masterpieces",
    "r&b": "r&b vibes",
    "folk": "folk acoustic",
    "latin": "latin music",
    "k-pop": "k-pop hits",
}

# Spotify 艺术家流派 → 我们的 genre（用于归类）
SPOTIFY_GENRE_MAP = {
    "pop": "pop", "dance pop": "pop", "synth pop": "pop", "art pop": "pop",
    "indie pop": "pop", "pop rock": "pop", "europop": "pop", "teen pop": "pop",
    "rock": "rock", "hard rock": "rock", "classic rock": "rock", "alternative rock": "rock",
    "indie rock": "rock", "punk rock": "rock", "blues rock": "rock", "metal": "rock",
    "electronic": "electronic", "edm": "electronic", "house": "electronic",
    "techno": "electronic", "dubstep": "electronic", "electro": "electronic",
    "trance": "electronic", "drum and bass": "electronic", "ambient": "electronic",
    "hip hop": "hip-hop", "hip-hop": "hip-hop", "rap": "hip-hop", "trap": "hip-hop",
    "gangster rap": "hip-hop", "east coast hip hop": "hip-hop", "drill": "hip-hop",
    "jazz": "jazz", "smooth jazz": "jazz", "bebop": "jazz", "swing": "jazz",
    "jazz fusion": "jazz", "vocal jazz": "jazz",
    "classical": "classical", "orchestra": "classical", "baroque": "classical",
    "opera": "classical", "symphony": "classical", "piano": "classical",
    "r&b": "r&b", "rhythm and blues": "r&b", "neo soul": "r&b",
    "contemporary r&b": "r&b", "soul": "r&b", "funk": "r&b",
    "folk": "folk", "singer-songwriter": "folk", "acoustic": "folk",
    "indie folk": "folk", "country": "folk", "americana": "folk",
    "latin": "latin", "reggaeton": "latin", "latin pop": "latin",
    "salsa": "latin", "bachata": "latin", "latin rock": "latin",
    "k-pop": "k-pop", "korean pop": "k-pop", "k-rap": "k-pop",
}

# 固定随机投影矩阵（12 → 64），种子固定保证可复现
_rng = np.random.RandomState(42)
_PROJECTION_MATRIX = _rng.randn(12, 64).astype(np.float32)


def init_spotify():
    """初始化 Spotify 客户端"""
    client_id = os.environ.get("SPOTIFY_CLIENT_ID")
    client_secret = os.environ.get("SPOTIFY_CLIENT_SECRET")
    if not client_id or not client_secret:
        raise RuntimeError(
            "请先设置 Spotify API 凭证:\n"
            "  export SPOTIFY_CLIENT_ID='your_client_id'\n"
            "  export SPOTIFY_CLIENT_SECRET='your_client_secret'\n\n"
            "获取方式: https://developer.spotify.com/dashboard → 创建 App"
        )
    auth_mgr = SpotifyClientCredentials(
        client_id=client_id, client_secret=client_secret
    )
    return spotipy.Spotify(auth_manager=auth_mgr)


def classify_mood(energy: float, valence: float) -> str:
    """
    energy × valence 决策矩阵 → mood:

              valence →
    energy ↓   < 0.35      0.35-0.65    > 0.65
      > 0.65   aggressive   energetic     happy
      0.35-0.65 sad         calm          romantic
      < 0.35   sad          chill         focus
    """
    if energy > 0.65:
        if valence < 0.35:
            return "aggressive"
        elif valence < 0.65:
            return "energetic"
        else:
            return "happy"
    elif energy > 0.35:
        if valence < 0.35:
            return "sad"
        elif valence < 0.65:
            return "calm"
        else:
            return "romantic"
    else:
        if valence < 0.35:
            return "sad"
        elif valence < 0.65:
            return "chill"
        else:
            return "focus"


def classify_scene(features: dict) -> str:
    """
    综合判断 scene：
    - 高能量 + 高 BPM → running / workout
    - 低能量 + 高原声 → sleeping / studying
    - 高适合跳舞 + 高能量 → party
    - 高器乐 + 低能量 → coding
    """
    energy = features.get("energy", 0.5)
    tempo = features.get("tempo", 120)
    acousticness = features.get("acousticness", 0.3)
    danceability = features.get("danceability", 0.5)
    instrumentalness = features.get("instrumentalness", 0.0)

    if energy > 0.7 and tempo > 120:
        if tempo > 140 or energy > 0.85:
            return "running"
        return "workout"
    elif energy < 0.35 and acousticness > 0.4:
        if instrumentalness > 0.5:
            return "studying"
        return "sleeping"
    elif danceability > 0.7 and energy > 0.5:
        return "party"
    elif instrumentalness > 0.5 and energy < 0.6:
        return "coding"
    elif energy < 0.4:
        return "dinner"
    else:
        return "commute"


def classify_tempo(bpm: float) -> str:
    if bpm < 100:
        return "slow"
    elif bpm < 140:
        return "medium"
    else:
        return "fast"


def classify_age(release_date: str) -> str:
    """根据发行日期分 '年代'"""
    if not release_date or len(release_date) < 4:
        return "2010s"
    year = int(release_date[:4])
    if year >= 2023:
        return "new"
    elif year >= 2010:
        return "2010s"
    elif year >= 2000:
        return "2000s"
    elif year >= 1990:
        return "90s"
    elif year >= 1980:
        return "80s"
    else:
        return "classic"


def map_genre(spotify_genres: list) -> str:
    """将 Spotify 艺术家流派映射到我们的 GENRES 词典"""
    if not spotify_genres:
        return "pop"  # 默认
    for sg in spotify_genres:
        sg_lower = sg.lower()
        if sg_lower in SPOTIFY_GENRE_MAP:
            mapped = SPOTIFY_GENRE_MAP[sg_lower]
            if mapped in GENRES:
                return mapped
    # 如果映射不上，从 GENRES 随机但偏向 pop
    return "pop"


def build_embedding(features: dict) -> str:
    """
    将 Spotify 12 维真实音频特征投影到 64 维 embedding。
    embedding 承载真实声学信息，使向量召回变得有意义。

    12 维特征:
      [danceability, energy, key/12, loudness_norm, mode,
       speechiness, acousticness, instrumentalness,
       liveness, valence, tempo_norm, popularity/100]
    """
    raw = np.array([
        features.get("danceability", 0.5),
        features.get("energy", 0.5),
        (features.get("key", 0) or 0) / 12.0,
        max(-1.0, min(1.0, (features.get("loudness", -10) or -10) / 60.0)),
        float(features.get("mode", 1) or 1),
        features.get("speechiness", 0.05),
        features.get("acousticness", 0.3),
        features.get("instrumentalness", 0.0),
        features.get("liveness", 0.15),
        features.get("valence", 0.5),
        max(0.0, min(1.0, (features.get("tempo", 120) or 120) / 200.0)),
        (features.get("popularity", 50) or 50) / 100.0,
    ], dtype=np.float32)

    emb = raw @ _PROJECTION_MATRIX  # (12,) @ (12, 64) → (64,)
    emb = emb / (np.linalg.norm(emb) + 1e-8)  # L2 归一化
    return json.dumps(emb.round(6).tolist())


def fetch_tracks(sp: spotipy.Spotify, num_songs: int = 5000) -> pd.DataFrame:
    """
    从 Spotify 拉取歌曲，返回符合项目 schema 的 DataFrame。
    """
    per_genre = max(50, num_songs // len(GENRES) + 1)
    all_tracks = []
    seen_ids = set()

    print(f"目标: {num_songs} 首歌, 每个流派 ~{per_genre} 首")
    print(f"流派: {GENRES}\n")

    for genre in GENRES:
        query = GENRE_SEARCH_QUERIES[genre]
        print(f"{tag(genre)} 搜索: '{query}' ...")

        try:
            # 搜索 track（用 playlist 类型搜索结果更多样）
            results = sp.search(q=query, type="track", limit=50, market="US")
            track_items = results["tracks"]["items"]

            # 翻页拿更多
            offset = 50
            while len(track_items) < per_genre and offset < 500:
                more = sp.search(q=query, type="track", limit=50, offset=offset, market="US")
                track_items.extend(more["tracks"]["items"])
                offset += 50
                time.sleep(0.1)

            # 去重 + 截断
            unique = []
            for t in track_items:
                if t["id"] not in seen_ids:
                    seen_ids.add(t["id"])
                    unique.append(t)
                if len(unique) >= per_genre:
                    break

            print(f"  → 找到 {len(unique)} 首新歌 (去重后)")

            # 批量获取音频特征（每次最多 100 个）
            track_ids = [t["id"] for t in unique]
            for batch_start in range(0, len(track_ids), 100):
                batch_ids = track_ids[batch_start:batch_start + 100]
                audio_features = sp.audio_features(batch_ids)

                for track, af in zip(
                    unique[batch_start:batch_start + 100],
                    audio_features
                ):
                    if af is None:
                        continue

                    # --- 特征映射 ---
                    # Spotify 艺术家流派 → 我们的 genre
                    artist_id = track["artists"][0]["id"]
                    # 某些 track 的艺术家信息不可用，用搜索时的 genre 兜底
                    try:
                        artist_info = sp.artist(artist_id)
                        spotify_genres = artist_info.get("genres", [])
                    except Exception:
                        spotify_genres = []

                    mapped_genre = map_genre(spotify_genres)
                    # 如果映射结果和搜索流派冲突，优先保留真实映射
                    # 但确保最终的 genre 列是有效的

                    mood = classify_mood(af["energy"], af["valence"])
                    tempo = classify_tempo(af["tempo"])
                    scene = classify_scene(af)
                    age = classify_age(track["album"]["release_date"])
                    embedding = build_embedding(af)

                    all_tracks.append({
                        "song_id": f"spotify_{track['id']}",
                        "title": track["name"],
                        "artist": track["artists"][0]["name"],
                        "genre": mapped_genre,
                        "mood": mood,
                        "tempo": tempo,
                        "scene": scene,
                        "age": age,
                        "popularity": float(track.get("popularity", 50)),
                        "duration_sec": track["duration_ms"] // 1000,
                        "embedding": embedding,
                    })

        except Exception as e:
            print(f"  {warn(f'流派 {genre!r} 拉取失败: {e}')}")
            continue

        # 避免 rate limit
        time.sleep(0.5)

    df = pd.DataFrame(all_tracks).drop_duplicates(subset="song_id")
    print(f"\n总计: {len(df)} 首 (去重后)")
    return df


def show_stats(df: pd.DataFrame):
    """打印数据统计"""
    print("\n" + "=" * 60)
    print("  数据分布统计")
    print("=" * 60)
    for col in ["genre", "mood", "tempo", "scene", "age"]:
        print(f"\n  [{col}]")
        counts = df[col].value_counts()
        for val, cnt in counts.items():
            bar = "█" * int(cnt / counts.max() * 20)
            print(f"    {val:<14s} {cnt:>5d}  {bar}")


def main():
    parser = argparse.ArgumentParser(description="从 Spotify 拉取真实音乐数据")
    parser.add_argument("--num-songs", type=int, default=5000, help="目标歌曲数")
    parser.add_argument("--output", type=str, default=None,
                        help="输出 CSV 路径（默认覆写 music_library.csv）")
    parser.add_argument("--stats-only", action="store_true",
                        help="只统计现有数据，不拉取")
    args = parser.parse_args()

    # 路径
    ROOT = Path(__file__).resolve().parent.parent
    output_path = args.output or str(ROOT / "data" / "music_db" / "music_library.csv")

    if args.stats_only:
        df = pd.read_csv(output_path)
        show_stats(df)
        return

    # 1. 初始化 Spotify
    sp = init_spotify()
    print("=" * 60)
    print("  Spotify 真实音乐数据拉取")
    print("=" * 60)

    # 2. 拉取数据
    df = fetch_tracks(sp, args.num_songs)

    # 3. 保存
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\n{tag('OK')} 数据已保存: {output_path}")

    # 4. 统计
    show_stats(df)


if __name__ == "__main__":
    main()
