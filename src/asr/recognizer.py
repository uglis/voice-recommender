"""
ASR 模块：音频 → 文本。
使用 OpenAI Whisper 做语音识别，内置 mock 模式用于无音频调试。
"""

import time
from pathlib import Path

from src.config import ASR_MODEL
from src.utils.color import tag

_whisper_model = None


def _get_model():
    """延迟加载 Whisper 模型（单例，避免重复加载）"""
    global _whisper_model
    if _whisper_model is None:
        import whisper
        print(f"{tag('ASR')} 正在加载 Whisper 模型: {ASR_MODEL} ...")
        _whisper_model = whisper.load_model(ASR_MODEL)
        print(f"{tag('ASR')} 加载完成")
    return _whisper_model


def transcribe(audio_path: str) -> dict:
    """
    语音识别。

    Args:
        audio_path: 音频文件路径 (.wav / .mp3 / .m4a)

    Returns:
        {"text": str, "latency_ms": float}
    """
    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"音频文件不存在: {audio_path}")

    start = time.time()

    # ---- 核心识别 ----
    model = _get_model()
    result = model.transcribe(str(path), language="zh", fp16=False)

    latency_ms = (time.time() - start) * 1000

    return {
        "text": result["text"].strip(),
        "latency_ms": round(latency_ms, 1),
    }


def transcribe_text(text: str) -> dict:
    """
    Mock 模式：直接用文本模拟 ASR 输出（调试/测试用）。
    不依赖音频文件和 Whisper 模型。
    """
    return {
        "text": text,
        "latency_ms": 0.0,
    }
