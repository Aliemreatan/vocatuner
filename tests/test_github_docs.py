"""Verify GitHub open-source README, visual assets, and strict zero-emoji rule."""

import re
from pathlib import Path

EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF]"
)


def test_readme_and_assets_exist_and_have_zero_emojis():
    root = Path(__file__).resolve().parents[1]
    readme = root / "README.md"
    assert readme.exists(), "README.md is missing"
    assert (root / "docs" / "assets" / "hero-banner.png").exists(), "hero-banner.png is missing"
    assert (root / "docs" / "assets" / "studio-ui-preview.png").exists(), "studio-ui-preview.png is missing"
    text = readme.read_text(encoding="utf-8")
    assert not EMOJI_RE.search(text), "Unicode emoji found in README.md"
    code_stripped = re.sub(r"```.*?```", "", text, flags=re.S)
    code_stripped = re.sub(r"https?://\S+", "", code_stripped)
    assert not re.search(r"(^|\s):[a-z][a-z0-9_+-]{2,}:(\s|$)", code_stripped), "Emoji shortcode found in README.md"
    for required in (
        "VocaTuner",
        "VoxCPM 2",
        "ZONOS3-Mini",
        "Orpheus TTS 3B",
        "Qwen3-TTS",
        "F5-TTS",
        "XTTS-v2",
        "Piper",
        "Google Colab",
        "Windows",
        "Apache-2.0",
        "MIT",
    ):
        assert required in text, f"Missing required term in README.md: {required}"
