"""Voice command recognition (Vosk / faster-whisper / text fallback) and intent parser."""

from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import queue
import re
import threading
from typing import Any

from core.commands import (
    CommandAction,
    CommandSource,
    DroneCommand,
    Priority,
    now_ms,
)


class VoiceIntentParser:
    """Maps transcribed speech phrases into normalized DroneCommands."""

    def __init__(
        self,
        wake_word: str = "aero",
        require_wake_word: bool = True,
        nudge_speed: float = 0.4,
        yaw_speed: float = 30.0,
        command_ttl_ms: int = 1200,
        ml_model_path: str | Path | None = None,
        ml_min_confidence: float = 0.65,
    ) -> None:
        self.wake_word = wake_word.strip().lower()
        self.require_wake_word = require_wake_word and bool(self.wake_word)
        self.nudge_speed = nudge_speed
        self.yaw_speed = yaw_speed
        self.command_ttl_ms = command_ttl_ms
        self.ml_min_confidence = ml_min_confidence
        self._ml_predictor: Any = None
        self.parser_mode = "rules"

        if ml_model_path:
            p = Path(ml_model_path)
            if p.exists():
                try:
                    from ml.voice_model import TorchVoiceIntentPredictor

                    self._ml_predictor = TorchVoiceIntentPredictor(p)
                    self.parser_mode = "pytorch_mlp"
                except Exception:
                    self._ml_predictor = None
                    self.parser_mode = "rules"

    def _intent_to_command(
        self,
        intent: str,
        raw_text: str,
        confidence: float,
        ref_ms: int,
    ) -> DroneCommand | None:
        if intent == "ESTOP":
            return DroneCommand(
                action=CommandAction.ESTOP,
                source=CommandSource.VOICE,
                priority=Priority.ESTOP,
                params={"raw_text": raw_text},
                confidence=confidence,
                ttl_ms=500,
                timestamp_ms=ref_ms,
            )
        simple_actions = {
            "TAKEOFF": (CommandAction.TAKEOFF, {}, 1000),
            "LAND": (CommandAction.LAND, {}, 1000),
            "HOVER": (CommandAction.HOVER, {}, 800),
            "FOLLOW_START": (CommandAction.FOLLOW_START, {"target_class": "person"}, 800),
            "FOLLOW_STOP": (CommandAction.FOLLOW_STOP, {}, 800),
            "TAIL_COME_CLOSE": (CommandAction.TAIL_COME_CLOSE, {}, 1000),
            "TAIL_MONITOR_RANGE": (CommandAction.TAIL_MONITOR_RANGE, {}, 1000),
            "CONFIRM": (CommandAction.CONFIRM, {}, 800),
            "CANCEL": (CommandAction.CANCEL, {}, 800),
        }
        if intent in simple_actions:
            act, extra, ttl = simple_actions[intent]
            params = dict(extra)
            params["raw_text"] = raw_text
            return DroneCommand(
                action=act,
                source=CommandSource.VOICE,
                params=params,
                confidence=confidence,
                ttl_ms=ttl,
                timestamp_ms=ref_ms,
            )
        vel_map = {
            "MOVE_LEFT": {"vx": 0.0, "vy": -self.nudge_speed, "vz": 0.0, "yaw_rate": 0.0},
            "MOVE_RIGHT": {"vx": 0.0, "vy": self.nudge_speed, "vz": 0.0, "yaw_rate": 0.0},
            "MOVE_FORWARD": {"vx": self.nudge_speed, "vy": 0.0, "vz": 0.0, "yaw_rate": 0.0},
            "MOVE_BACK": {"vx": -self.nudge_speed, "vy": 0.0, "vz": 0.0, "yaw_rate": 0.0},
            "MOVE_UP": {"vx": 0.0, "vy": 0.0, "vz": self.nudge_speed, "yaw_rate": 0.0},
            "MOVE_DOWN": {"vx": 0.0, "vy": 0.0, "vz": -self.nudge_speed, "yaw_rate": 0.0},
            "TURN_LEFT": {"vx": 0.0, "vy": 0.0, "vz": 0.0, "yaw_rate": -self.yaw_speed},
            "TURN_RIGHT": {"vx": 0.0, "vy": 0.0, "vz": 0.0, "yaw_rate": self.yaw_speed},
        }
        if intent in vel_map:
            params = dict(vel_map[intent])
            params["raw_text"] = raw_text
            return DroneCommand(
                action=CommandAction.VELOCITY,
                source=CommandSource.VOICE,
                params=params,
                confidence=confidence,
                ttl_ms=self.command_ttl_ms,
                timestamp_ms=ref_ms,
            )
        return None

    @staticmethod
    def _normalize(text: str) -> str:
        cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        return re.sub(r"\s+", " ", cleaned).strip()

    def parse(
        self,
        text: str,
        confidence: float = 1.0,
        bypass_wake_word: bool = False,
        current_ms: int | None = None,
    ) -> DroneCommand | None:
        ref_ms = now_ms() if current_ms is None else current_ms
        norm = self._normalize(text)
        if not norm:
            return None

        # Emergency stop bypasses wake word intentionally for safety
        if any(p in norm for p in ("emergency stop", "e stop", "estop", "kill motors", "abort")):
            return self._intent_to_command("ESTOP", text, confidence, ref_ms)
        if self._ml_predictor is not None:
            pre_intent, pre_conf = self._ml_predictor.predict(norm)
            if pre_intent == "ESTOP" and pre_conf >= 0.80:
                return self._intent_to_command("ESTOP", text, min(confidence, pre_conf), ref_ms)

        if self.require_wake_word and not bypass_wake_word:
            if not norm.startswith(self.wake_word + " ") and norm != self.wake_word:
                return None
            norm = norm[len(self.wake_word) :].strip()
            if not norm:
                return None

        if self._ml_predictor is not None:
            intent, ml_conf = self._ml_predictor.predict(norm)
            if intent == "NONE" and ml_conf >= self.ml_min_confidence:
                return None
            if intent != "NONE" and ml_conf >= self.ml_min_confidence:
                cmd = self._intent_to_command(intent, text, min(confidence, ml_conf), ref_ms)
                if cmd is not None:
                    return cmd

        if any(p in norm for p in ("take off", "takeoff", "launch")):
            return DroneCommand(
                action=CommandAction.TAKEOFF,
                source=CommandSource.VOICE,
                params={"raw_text": text},
                confidence=confidence,
                ttl_ms=1000,
                timestamp_ms=ref_ms,
            )

        if any(p in norm for p in ("land now", "land", "touch down", "descend and land")):
            return DroneCommand(
                action=CommandAction.LAND,
                source=CommandSource.VOICE,
                params={"raw_text": text},
                confidence=confidence,
                ttl_ms=1000,
                timestamp_ms=ref_ms,
            )

        if any(p in norm for p in ("stop following", "unfollow", "cancel follow")):
            return self._intent_to_command("FOLLOW_STOP", text, confidence, ref_ms)

        if any(p in norm for p in ("come close", "come closer", "listen to command", "listen to me", "stay closer", "listen mode")):
            return self._intent_to_command("TAIL_COME_CLOSE", text, confidence, ref_ms)

        if any(p in norm for p in ("stay in range", "monitor", "keep distance", "keep your distance", "stay back")):
            return self._intent_to_command("TAIL_MONITOR_RANGE", text, confidence, ref_ms)

        if any(p in norm for p in ("follow me", "follow person", "start following", "track person", "follow")):
            return DroneCommand(
                action=CommandAction.FOLLOW_START,
                source=CommandSource.VOICE,
                params={"target_class": "person", "raw_text": text},
                confidence=confidence,
                ttl_ms=800,
                timestamp_ms=ref_ms,
            )

        if any(p in norm for p in ("hover", "hold", "freeze", "stop")):
            return DroneCommand(
                action=CommandAction.HOVER,
                source=CommandSource.VOICE,
                params={"raw_text": text},
                confidence=confidence,
                ttl_ms=800,
                timestamp_ms=ref_ms,
            )

        if norm in {"confirm", "yes", "proceed"}:
            return DroneCommand(
                action=CommandAction.CONFIRM,
                source=CommandSource.VOICE,
                params={"raw_text": text},
                confidence=confidence,
                ttl_ms=800,
                timestamp_ms=ref_ms,
            )

        if norm in {"cancel", "never mind", "no"}:
            return DroneCommand(
                action=CommandAction.CANCEL,
                source=CommandSource.VOICE,
                params={"raw_text": text},
                confidence=confidence,
                ttl_ms=800,
                timestamp_ms=ref_ms,
            )

        # Directional and yaw motion commands
        directional_patterns: list[tuple[tuple[str, ...], dict[str, float]]] = [
            (("turn left", "rotate left", "yaw left"), {"vx": 0.0, "vy": 0.0, "vz": 0.0, "yaw_rate": -self.yaw_speed}),
            (("turn right", "rotate right", "yaw right"), {"vx": 0.0, "vy": 0.0, "vz": 0.0, "yaw_rate": self.yaw_speed}),
            (("move left", "go left", "strafe left", "left"), {"vx": 0.0, "vy": -self.nudge_speed, "vz": 0.0, "yaw_rate": 0.0}),
            (("move right", "go right", "strafe right", "right"), {"vx": 0.0, "vy": self.nudge_speed, "vz": 0.0, "yaw_rate": 0.0}),
            (("move forward", "go forward", "forward", "come closer"), {"vx": self.nudge_speed, "vy": 0.0, "vz": 0.0, "yaw_rate": 0.0}),
            (("move back", "go back", "backward", "back up", "back"), {"vx": -self.nudge_speed, "vy": 0.0, "vz": 0.0, "yaw_rate": 0.0}),
            (("move up", "go up", "climb", "higher", "up"), {"vx": 0.0, "vy": 0.0, "vz": self.nudge_speed, "yaw_rate": 0.0}),
            (("move down", "go down", "descend", "lower", "down"), {"vx": 0.0, "vy": 0.0, "vz": -self.nudge_speed, "yaw_rate": 0.0}),
        ]

        for phrases, vel in directional_patterns:
            if any(p in norm for p in phrases):
                params = dict(vel)
                params["raw_text"] = text
                return DroneCommand(
                    action=CommandAction.VELOCITY,
                    source=CommandSource.VOICE,
                    params=params,
                    confidence=confidence,
                    ttl_ms=self.command_ttl_ms,
                    timestamp_ms=ref_ms,
                )

        return None


class VoiceListener:
    """Optional background mic ASR (Vosk or faster-whisper) with direct text injection fallback."""

    def __init__(self, cfg: dict[str, Any] | None = None, safety_cfg: dict[str, Any] | None = None) -> None:
        cfg = cfg or {}
        safety_cfg = safety_cfg or {}
        self.enabled = bool(cfg.get("enabled", True))
        self.parser = VoiceIntentParser(
            wake_word=str(cfg.get("wake_word", "aero")),
            require_wake_word=bool(cfg.get("require_wake_word", True)),
            nudge_speed=float(safety_cfg.get("manual_nudge_speed", 0.4)),
            yaw_speed=float(safety_cfg.get("manual_yaw_speed", 30.0)),
            command_ttl_ms=int(cfg.get("command_ttl_ms", 1200)),
            ml_model_path=cfg.get("ml_model_path") if cfg.get("use_dl_model", True) else None,
            ml_min_confidence=float(cfg.get("ml_min_confidence", 0.65)),
        )
        self.sample_rate = int(cfg.get("sample_rate", 16000))
        self.min_confidence = float(cfg.get("min_confidence", 0.55))
        self._commands: deque[DroneCommand] = deque()
        self.last_transcript: str = ""
        self.active_engine = "text"
        self._running = False
        self._thread: threading.Thread | None = None
        self._vosk_model_path = str(cfg.get("vosk_model_path", ""))
        self._whisper_size = str(cfg.get("whisper_model_size", "tiny.en"))
        self._requested_engine = str(cfg.get("engine", "auto"))

    def start(self) -> None:
        if not self.enabled or self._requested_engine == "text":
            self.active_engine = "text"
            return

        if self._requested_engine in {"auto", "vosk"} and self._vosk_model_path:
            if self._try_start_vosk():
                return

        if self._requested_engine in {"auto", "faster_whisper"}:
            if self._try_start_whisper():
                return

        self.active_engine = "text"

    def _try_start_vosk(self) -> bool:
        try:
            import sounddevice as sd  # type: ignore
            from vosk import KaldiRecognizer, Model  # type: ignore

            model = Model(self._vosk_model_path)
            rec = KaldiRecognizer(model, self.sample_rate)
            audio_q: queue.Queue[bytes] = queue.Queue()
            self._running = True
            self.active_engine = "vosk"

            def _worker() -> None:
                def _cb(indata, _frames, _time, _status) -> None:
                    audio_q.put(bytes(indata))

                with sd.RawInputStream(
                    samplerate=self.sample_rate,
                    blocksize=4000,
                    dtype="int16",
                    channels=1,
                    callback=_cb,
                ):
                    while self._running:
                        try:
                            data = audio_q.get(timeout=0.2)
                        except queue.Empty:
                            continue
                        if rec.AcceptWaveform(data):
                            payload = json.loads(rec.Result())
                            text = payload.get("text", "").strip()
                            if text:
                                self.submit_text(text, confidence=0.9)

            self._thread = threading.Thread(target=_worker, daemon=True)
            self._thread.start()
            return True
        except Exception:
            self._running = False
            return False

    def _try_start_whisper(self) -> bool:
        try:
            import numpy as np
            import sounddevice as sd  # type: ignore
            from faster_whisper import WhisperModel  # type: ignore

            model = WhisperModel(self._whisper_size, device="cpu", compute_type="int8")
            self._running = True
            self.active_engine = "faster_whisper"
            chunk_seconds = 2.0

            def _worker() -> None:
                while self._running:
                    audio = sd.rec(
                        int(chunk_seconds * self.sample_rate),
                        samplerate=self.sample_rate,
                        channels=1,
                        dtype="float32",
                    )
                    sd.wait()
                    flat = audio.reshape(-1)
                    if float(np.sqrt(np.mean(flat**2))) < 0.015:
                        continue
                    segments, _ = model.transcribe(flat, language="en", beam_size=1)
                    text = " ".join(seg.text.strip() for seg in segments).strip()
                    if text:
                        self.submit_text(text, confidence=0.85)

            self._thread = threading.Thread(target=_worker, daemon=True)
            self._thread.start()
            return True
        except Exception:
            self._running = False
            return False

    def submit_text(
        self,
        text: str,
        confidence: float = 1.0,
        bypass_wake_word: bool = False,
        current_ms: int | None = None,
    ) -> DroneCommand | None:
        """Inject a recognized or typed phrase directly into the intent parser."""
        self.last_transcript = text
        if confidence < self.min_confidence:
            return None
        cmd = self.parser.parse(
            text,
            confidence=confidence,
            bypass_wake_word=bypass_wake_word,
            current_ms=current_ms,
        )
        if cmd is not None:
            self._commands.append(cmd)
        return cmd

    def poll(self) -> list[DroneCommand]:
        out: list[DroneCommand] = []
        while self._commands:
            out.append(self._commands.popleft())
        return out

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
