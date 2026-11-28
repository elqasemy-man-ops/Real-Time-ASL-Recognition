from __future__ import annotations

import base64
import json
import shutil
import subprocess
import threading
from dataclasses import dataclass
from typing import Any


class SpeechError(RuntimeError):
    pass


@dataclass(frozen=True)
class VoiceOption:
    id: str
    name: str
    language: str = ""


class Pyttsx3Backend:
    def __init__(self) -> None:
        import pyttsx3

        self.engine: Any = pyttsx3.init()
        voices = self.engine.getProperty("voices") or []
        self._voices = tuple(
            VoiceOption(
                str(getattr(item, "id", "")),
                str(getattr(item, "name", "Voix")),
                str(getattr(item, "language", "") or ""),
            )
            for item in voices
        )

    @property
    def voices(self) -> tuple[VoiceOption, ...]:
        return self._voices

    def set_rate(self, value: int) -> None:
        self.engine.setProperty("rate", int(value))

    def set_voice(self, voice_id: str) -> None:
        if voice_id:
            self.engine.setProperty("voice", voice_id)

    def speak(self, text: str) -> None:
        self.engine.say(text)
        self.engine.runAndWait()

    def stop(self) -> None:
        self.engine.stop()

    def close(self) -> None:
        self.stop()


class SystemSpeechBackend:
    def __init__(self) -> None:
        executable = shutil.which("powershell.exe") or shutil.which("powershell")
        if not executable:
            raise SpeechError("PowerShell/System.Speech indisponible.")
        self.executable = executable
        self._process: subprocess.Popen[str] | None = None
        self._process_lock = threading.Lock()
        voices = self._read_voices()
        self._voices = voices or (VoiceOption("", "Voix Windows par défaut"),)

    @staticmethod
    def _encode(value: str) -> str:
        return base64.b64encode(value.encode("utf-8")).decode("ascii")

    def _run(self, script: str, timeout: float = 15.0) -> str:
        result = subprocess.run(
            [self.executable, "-NoProfile", "-NonInteractive", "-Command", "-"],
            input=script,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        if result.returncode != 0:
            raise SpeechError(result.stderr.strip() or "System.Speech a échoué.")
        return result.stdout

    def _read_voices(self) -> tuple[VoiceOption, ...]:
        script = (
            "Add-Type -AssemblyName System.Speech\n"
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer\n"
            "$s.GetInstalledVoices() | ForEach-Object { $_.VoiceInfo.Name } | ConvertTo-Json -Compress\n"
            "$s.Dispose()\n"
        )
        try:
            output = self._run(script).strip().lstrip("\ufeff")
            names = json.loads(output) if output else []
            if isinstance(names, str):
                names = [names]
            return tuple(VoiceOption(str(name), str(name)) for name in names)
        except Exception:
            return ()

    @property
    def voices(self) -> tuple[VoiceOption, ...]:
        return self._voices

    def set_rate(self, value: int) -> None:
        self.rate = int(value)

    def set_voice(self, voice_id: str) -> None:
        self.voice_id = str(voice_id)

    def speak(self, text: str) -> None:
        rate = max(-10, min(10, round((getattr(self, "rate", 200) - 200) / 20)))
        voice = self._encode(str(getattr(self, "voice_id", "")))
        payload = self._encode(text)
        script = (
            "Add-Type -AssemblyName System.Speech\n"
            f"$text = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('{payload}'))\n"
            f"$voice = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('{voice}'))\n"
            f"$s = New-Object System.Speech.Synthesis.SpeechSynthesizer\n"
            f"$s.Rate = {rate}\n"
            "if ($voice.Length -gt 0) { try { $s.SelectVoice($voice) } catch { } }\n"
            "$s.Speak($text)\n"
            "$s.Dispose()\n"
        )
        try:
            process = subprocess.Popen(
                [self.executable, "-NoProfile", "-NonInteractive", "-Command", "-"],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
            )
            with self._process_lock:
                self._process = process
            assert process.stdin is not None
            process.stdin.write(script)
            process.stdin.close()
            process.wait()
        except Exception as exc:
            raise SpeechError(f"Lecture vocale impossible: {exc}") from exc
        finally:
            with self._process_lock:
                self._process = None

    def stop(self) -> None:
        with self._process_lock:
            process = self._process
            if process is not None and process.poll() is None:
                process.terminate()

    def close(self) -> None:
        self.stop()


class SpeechEngine:
    def __init__(self) -> None:
        self._backend: Any = None
        self._lock = threading.Lock()
        errors: list[str] = []
        for factory in (Pyttsx3Backend, SystemSpeechBackend):
            try:
                self._backend = factory()
                break
            except Exception as exc:
                errors.append(str(exc))
        if self._backend is None:
            raise SpeechError("Aucune voix disponible : " + " ; ".join(errors))

        self._voices = tuple(self._backend.voices)
        self._rate = 200
        self._voice_id = self._voices[0].id if self._voices else ""
        if self._voice_id:
            self._backend.set_voice(self._voice_id)

    @property
    def voices(self) -> tuple[VoiceOption, ...]:
        return self._voices

    @property
    def rate(self) -> int:
        return self._rate

    def set_rate(self, value: int) -> None:
        self._rate = int(value)
        self._backend.set_rate(self._rate)

    @property
    def voice_id(self) -> str:
        return self._voice_id

    def set_voice(self, voice_id: str) -> None:
        self._voice_id = str(voice_id)
        self._backend.set_voice(self._voice_id)

    def speak(self, text: str) -> None:
        with self._lock:
            self._backend.speak(text)

    def stop(self) -> None:
        self._backend.stop()

    def close(self) -> None:
        self.stop()
        self._backend.close()
