"""generators — 视频素材生成器 (bumper/TTS/卡片/图表). Author: Jimi"""

from generators.bumper import run_bumper
from generators.tts import synthesize as tts_synthesize
from generators.card import render_data_cards, run_card_renderer
from generators.chart import generate_charts, run_chart_generator

__all__ = [
    "run_bumper",
    "tts_synthesize",
    "render_data_cards",
    "run_card_renderer",
    "generate_charts",
    "run_chart_generator",
]
