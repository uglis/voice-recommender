# 🎵 语音驱动音乐推荐系统

> 基于语音输入的端到端音乐推荐系统，覆盖 ASR → NLU → 召回 → 排序完整 pipeline，支持向量检索与多种排序模型切换，附带全链路性能分析。

---

## 系统架构

```
语音输入 (麦克风)
     │
     ▼
┌─────────────────┐
│   ASR 语音识别   │  Whisper (tiny/medium) 
│  音频 → 文本     │  + mock 模式用于调试
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   NLU 意图解析   │  规则引擎 (中文关键词 → 结构化 slots)
│  文本 → slots   │  可选 TF-IDF + Logistic Regression
└────────┬────────┘
         │  { scene, mood, genre, num }
         ▼
┌─────────────────┐
│   召回 Recall    │  标签匹配 (精确 + 降级)
│  5k → 200 候选   │  FAISS 向量检索 (ANN, cosine 相似度)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   排序 Ranking   │  LR (liblinear) / FM (SGD 手写)
│  200 → Top-K     │  66 维特征: user + item + cross
└────────┬────────┘
         │
         ▼
   推荐结果 + Spotify 试听链接
```

---

## 技术栈

| 层 | 技术 |
|---|------|
| 语音识别 | OpenAI Whisper |
| 意图理解 | 中文规则引擎 + jieba 分词 + sklearn TF-IDF |
| 向量召回 | FAISS (IndexFlatIP, cosine 等价内积) |
| 排序模型 | Logistic Regression (liblinear) + Factorization Machines (纯 NumPy SGD) |
| 特征工程 | 66 维: user query one-hot (26) + item one-hot (35) + 交叉匹配 (3) + 数值 (2) |
| 数据 | Spotify 真实歌曲数据 (TidyTuesday, ~5000 首, 12 维音频特征 → 64 维 embedding) |
| 性能工具 | 逐阶段延迟分析 / 多并发 QPS 压测 / embedding 维度对比 / 模型对比 |

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

核心依赖：`numpy pandas scikit-learn faiss-cpu`。  
语音模式额外需要：`openai-whisper sounddevice soundfile`。

### 2. 生成数据

```bash
# 下载真实 Spotify 数据集并转换为项目格式（零门槛，无需注册）
python src/utils/fetch_real_data.py --num-songs 5000
```

数据来源：[TidyTuesday Spotify Songs](https://github.com/rfordatascience/tidytuesday/blob/master/data/2020/2020-01-21/readme.md)（CC0 公开数据集）。

音频特征映射：

| 我们的标签 | 映射方式 |
|-----------|---------|
| mood | energy × valence 二维决策矩阵 |
| tempo | 真实 BPM: <100 slow, 100-140 medium, >140 fast |
| scene | danceability + energy + acousticness + tempo 综合判定 |
| embedding | 12 维音频特征 → 随机投影 → 64 维 L2 归一化 |

### 3. 运行 Pipeline

```bash
# 文本模式（开箱即用）
python src/utils/demo.py text

# 语音模式（需要麦克风 + Whisper）
python src/utils/demo.py voice
```

或一行代码调用：

```python
from src.pipeline.engine import run_pipeline, pretty_print
pretty_print(run_pipeline("推荐5首适合跑步的歌"))
```

输出示例：

```
  Query:  "推荐5首适合跑步的歌"
  Intent: recommend_music
  Slots:  {'scene': 'running', 'mood': None, ...}
  Recall: vector (200 candidates)
  ──────────────────────────────────────────────────
   1. Symphony Of Destruction   │ Megadeth         │ rock  │ energetic │ score=0.97
      🎧 https://open.spotify.com/track/51TG9W3y9qyO8BY5RXKgnZ
   2. I Had a Dream, Joe        │ Nick Cave        │ rock  │ energetic │ score=0.96
      🎧 https://open.spotify.com/track/0s1PewZjIU8DJqxktjeZaX
```

---

## 项目结构

```
voice-recommender/
├── requirements.txt
├── README.md
├── src/
│   ├── config.py                # 全局配置（模型/策略切换）
│   ├── asr/
│   │   └── recognizer.py        # Whisper ASR + mock 模式
│   ├── nlu/
│   │   └── parser.py            # 规则引擎 + TF-IDF 分类器
│   ├── recall/
│   │   └── retriever.py         # 标签召回 + FAISS 向量召回
│   ├── ranking/
│   │   └── ranker.py            # LR 基线 + FM（纯 NumPy 手写）
│   ├── pipeline/
│   │   └── engine.py            # 主流程 + 全链路延迟追踪
│   ├── utils/
│   │   ├── demo.py              # 交互式 Demo（文字/语音）
│   │   ├── fetch_real_data.py   # Spotify 真实数据下载 + 特征映射
│   │   ├── benchmark.py         # 性能基准测试
│   │   └── generate_data.py     # 合成数据生成器
│   └── data/
│       ├── music_db/music_library.csv    # 音乐库
│       ├── audio/                        # 录音文件
│       └── query_samples.json            # NLU 标注样本
```

---

## 模块详解

### ASR — 语音识别

- **模型**：OpenAI Whisper（支持 tiny/base/small/medium，config 切换）
- **接口**：`transcribe(audio_path)` → `{"text": "...", "latency_ms": ...}`
- **Mock 模式**：`transcribe_text("...")` 直接传文本，调试时不依赖音频文件

### NLU — Query 理解

输入 "帮我推荐三首适合跑步的歌" → 输出结构化意图：

```json
{
  "intent": "recommend_music",
  "slots": { "scene": "running", "mood": null, "genre": null, "num": 3 }
}
```

- **Rule 模式**（默认）：中文关键词词典 → 标签映射，<0.1ms
- **TF-IDF 模式**：训练 Logistic Regression 多标签分类器

### Recall — 召回

从 5000 首歌中快速筛选 200 候选，两种策略可通过 `config.RECALL_MODE` 切换：

| 策略 | 原理 | 延迟 | 特点 |
|------|------|------|------|
| Tag | 标签精确匹配 + 降级 fallback | ~1ms | 高精度，可解释 |
| Vector | FAISS ANN cosine 相似度 | ~5ms | 泛化好，语义匹配 |

**向量召回的 query embedding**：根据 slots 推导"理想音频特征"→ 投影到与歌曲相同的 64 维空间，使语义查询 ("跑步") 自动靠近高能量+高 BPM 的歌曲。

### Ranking — 排序

从 200 候选排序出 Top-K。66 维特征包括：用户侧 one-hot (26)、物品侧 one-hot (35)、交叉匹配 (3)、数值特征 (2)。

| 模型 | 训练 | 推理 | 参数 | 特点 |
|------|------|------|------|------|
| LR | ~7ms | ~3.5ms | 66 | 基线，liblinear solver |
| FM | ~185ms | ~3.5ms | 1,123 | 自动学习二阶特征交互 |

FM 核心公式：`y = w0 + Σ w_i·x_i + ΣΣ <v_i, v_j>·x_i·x_j`

---

## 性能基准

运行 `python src/utils/benchmark.py` 可得到完整的性能报告：

### 延迟分析

| Stage | Mean | P50 | P99 |
|-------|------|-----|-----|
| NLU | 0.0ms | 0.0ms | 0.1ms |
| Recall | 0.7ms | 0.5ms | 2.2ms |
| Ranking | 4.2ms | 4.2ms | 4.4ms |
| **Total** | **~5ms** | — | — |

### Embedding 维度对比

| Dim | Search Time | Index Size | vs 256-dim |
|-----|-------------|------------|------------|
| 32 | 0.02ms | 0.6 MB | **78% faster, 88% less memory** |
| 64 | 0.03ms | 1.2 MB | 67% faster, 75% less |
| 128 | 0.06ms | 2.4 MB | 33% faster, 51% less |
| 256 | 0.09ms | 4.9 MB | baseline |

### QPS 压测

并发 1→20 线程，QPS 稳定 ~225，每请求延迟 ~4.5ms（Python GIL 限制 CPU 并行）。

---

## 配置切换

所有策略在 `src/config.py` 中一键切换：

```python
RECALL_MODE = "vec"    # "tag" | "vec"
RANKING_MODE = "lr"    # "lr"  | "fm"
NLU_MODE = "rule"      # "rule" | "tfidf"
ASR_MODEL = "medium"   # "tiny" | "base" | "small" | "medium"
EMBEDDING_DIM = 64     # 可降到 32 对比性能
```

---

## 可写进简历的亮点

- 实现了完整的 **ASR → NLU → Recall → Ranking** 推荐 pipeline，支持规则/向量两种召回策略和 LR/FM 两种排序模型切换
- 通过 **FAISS ANN** 实现向量召回，将 12 维真实 Spotify 音频特征投影到 64 维 embedding 空间，embedding 从 128 降至 32 时召回延迟降低 **67%**，内存降低 **75%**
- 设计了完整的**性能基准测试框架**，覆盖逐阶段延迟分析（P50/P99）、多并发 QPS 压测、模型对比实验
- 手写 **Factorization Machines**（纯 NumPy SGD），理解并实现了二阶特征自动交互的核心公式

---

## License

MIT
