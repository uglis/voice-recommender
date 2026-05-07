"""
语音推荐系统交互式 Demo。

两种模式：
  1. 语音模式: python src/utils/demo.py voice
     按 Enter 开始录音 → 说话 → 按 Enter 停止 → 自动 ASR → 推荐 → 输出 Spotify 链接

  2. 文本模式: python src/utils/demo.py text
     直接输入文字查询

推荐结果带可点击的 Spotify 试听链接（浏览器打开即可试听 30 秒预览）。
"""

import os
import sys
import time
import argparse
from pathlib import Path

# 确保项目根目录在 sys.path 中 (demo.py → utils → src → root)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.pipeline.engine import run_pipeline, pretty_print
from src.utils.color import dim

AUDIO_DIR = _PROJECT_ROOT / "data" / "audio"

SAMPLE_RATE = 16000  # Whisper 推荐采样率
MAX_DURATION = 15    # 最长录音秒数


def record_audio(output_path: str) -> str:
    """按 Enter 开始/停止录音，保存为 WAV"""
    import sounddevice as sd
    import soundfile as sf
    import numpy as np

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    input("\n按 Enter 开始录音...")
    print("录音中... (说话吧，按 Enter 停止)")

    # 开始录音
    recording = []
    def callback(indata, frames, time_info, status):
        recording.append(indata.copy())

    stream = sd.InputStream(
        samplerate=SAMPLE_RATE, channels=1, callback=callback
    )
    stream.start()

    input()  # 等待用户按 Enter 停止

    stream.stop()
    stream.close()

    if not recording:
        print("警告: 没有录到声音，请重试")
        return ""

    audio = np.concatenate(recording, axis=0)

    # 限制最长时长
    max_samples = SAMPLE_RATE * MAX_DURATION
    if len(audio) > max_samples:
        audio = audio[:max_samples]
        print(f"警告: 录音超过 {MAX_DURATION}s，已截断")

    duration = len(audio) / SAMPLE_RATE
    sf.write(output_path, audio, SAMPLE_RATE)
    print(f"录音完成: {duration:.1f}s -> {output_path}")

    return output_path


def voice_mode():
    """语音模式：录音 → ASR → Pipeline"""
    print("=" * 60)
    print("  语音推荐系统 - 语音模式")
    print("=" * 60)

    audio_path = str(AUDIO_DIR / "recording.wav")
    path = record_audio(audio_path)
    if not path:
        return

    # ASR（延迟导入，文本模式不需要装 whisper）
    from src.asr.recognizer import transcribe as asr_transcribe
    print("\n正在识别...")
    asr_result = asr_transcribe(path)
    text = asr_result["text"]
    print(f"   识别结果: \"{text}\"")
    print(f"   ASR 延迟: {asr_result['latency_ms']:.0f}ms")

    # Pipeline
    print("\n正在推荐...")
    result = run_pipeline(text, top_k=10)
    pretty_print(result)


def text_mode():
    """文本模式：输入文字 → Pipeline"""
    print("=" * 60)
    print("  语音推荐系统 - 文本模式")
    print("=" * 60)
    print("  示例: 推荐5首适合跑步的歌  |  来3首安静的jazz  |  适合学习的音乐")
    print("  输入 'q' 退出\n")

    while True:
        try:
            text = input("查询: ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not text:
            continue
        if text.lower() == 'q':
            break

        print()
        result = run_pipeline(text, top_k=10)
        pretty_print(result)
        print()


def main():
    parser = argparse.ArgumentParser(description="语音推荐系统 Demo")
    parser.add_argument(
        "mode", nargs="?", default="text", choices=["voice", "text"],
        help="voice=录音模式, text=文字输入模式"
    )
    args = parser.parse_args()

    if args.mode == "voice":
        voice_mode()
    else:
        text_mode()


if __name__ == "__main__":
    main()
