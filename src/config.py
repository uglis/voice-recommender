"""
全局配置文件。
所有路径、超参数集中管理，方便后续调参和对比实验。
"""

from pathlib import Path

# --- 路径 ---
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
AUDIO_DIR = DATA_DIR / "audio"          # 用户语音文件
MUSIC_DB_DIR = DATA_DIR / "music_db"     # 音乐库数据
CACHE_DIR = DATA_DIR / "cache"           # 模型缓存 / 中间结果

MUSIC_CSV = MUSIC_DB_DIR / "music_library.csv"
QUERY_SAMPLES = DATA_DIR / "query_samples.json"

# --- ASR ---
ASR_MODEL = "medium"  # Whisper 模型大小: tiny / base / small / medium

# --- NLU ---
NLU_MODE = "rule"  # "rule" | "tfidf" |

# --- Recall ---
RECALL_MODE = "vec"          # "tag" | "vec"
RECALL_TOP_K = 200            # 召回返回的候选数
EMBEDDING_DIM = 64            # 向量维度

# --- Ranking ---
RANKING_MODE = "lr"          # "lr" | "fm"
RANK_TOP_K = 10               # 最终返回结果数

# --- Performance ---
TARGET_LATENCY_MS = 300       # 目标总延迟 (ms)
