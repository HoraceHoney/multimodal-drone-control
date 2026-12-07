"""Tests for PyTorch VoiceIntentMLP training and natural-language inference."""

from __future__ import annotations

from core.commands import CommandAction
from ml.train_voice_intent import train_voice_model
from ml.voice_model import TorchVoiceIntentPredictor
from perception.voice_listener import VoiceIntentParser


def test_train_and_parse_with_voice_intent_mlp(tmp_path) -> None:
    ckpt = tmp_path / "voice_intent_mlp.pt"
    plot = tmp_path / "voice.png"
    metrics = train_voice_model(
        samples_per_class=90,
        epochs=18,
        checkpoint_out=ckpt,
        plot_out=plot,
    )
    assert metrics["test_acc"] >= 0.90
    assert ckpt.exists()
    assert plot.exists()

    predictor = TorchVoiceIntentPredictor(ckpt)
    intent, conf = predictor.predict("please lift off into the air")
    assert intent == "TAKEOFF"
    assert conf > 0.60

    neg_intent, _ = predictor.predict("open the landing page on chrome")
    assert neg_intent == "NONE"

    parser = VoiceIntentParser(
        wake_word="aero",
        require_wake_word=True,
        ml_model_path=ckpt,
        ml_min_confidence=0.65,
    )
    assert parser.parser_mode == "pytorch_mlp"
    assert parser.parse("aero please get airborne now").action == CommandAction.TAKEOFF
    assert parser.parse("aero lock onto the human").action == CommandAction.FOLLOW_START
    assert parser.parse("please get airborne now") is None  # wake-word still enforced
    assert parser.parse("cut power immediately").action == CommandAction.ESTOP  # ESTOP bypasses wake word
