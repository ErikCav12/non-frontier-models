"""
v6: Voice-to-text with local LLM post-processing pipeline.

Pipeline: Record → Whisper → Clean & Extract Actions → Flag Words → Correct → Paste
"""

import json
import re
import subprocess
import signal
import os
import threading
from datetime import datetime

import rumps
from openai import OpenAI, APIConnectionError
from pynput import keyboard

RECORDING_PATH = "/tmp/voice_recording.wav"
WHISPER_MODEL = "/opt/homebrew/share/whisper-cpp/ggml-small.en.bin"
HISTORY_DIR = os.path.expanduser("~/.voice-history")
DICTIONARY_PATH = os.path.join(HISTORY_DIR, "dictionary.json")
MIN_DURATION = 0.5
OLLAMA_BASE_URL = "http://localhost:11434/v1"
OLLAMA_MODEL = "llama3.2:3b"

os.makedirs(HISTORY_DIR, exist_ok=True)


class VoiceToTextApp(rumps.App):
    def __init__(self):
        super().__init__(
            "VTT",
            title="🎙️ ",
            menu=["Status: Idle", None, "Open History Folder"],
        )
        self.recording = False
        self.rec_process = None
        self.status_item = self.menu["Status: Idle"]
        self.llm_client = OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")
        self.dictionary = self._load_dictionary()
        self._dict_lock = threading.Lock()

        listener = keyboard.Listener(
            on_press=self.on_press,
            on_release=self.on_release,
        )
        listener.daemon = True
        listener.start()

    def set_status(self, status: str, icon: str):
        """Update menu bar icon and status menu item."""
        self.title = icon
        self.status_item.title = f"Status: {status}"

    @rumps.clicked("Open History Folder")
    def open_history(self, _):
        subprocess.run(["open", HISTORY_DIR])

    # -- Dictionary --------------------------------------------------------

    def _load_dictionary(self) -> dict[str, str]:
        if os.path.exists(DICTIONARY_PATH):
            with open(DICTIONARY_PATH) as f:
                return json.load(f)
        return {}

    def _save_dictionary(self):
        with self._dict_lock:
            with open(DICTIONARY_PATH, "w") as f:
                json.dump(self.dictionary, f, indent=2)

    def apply_dictionary(self, text: str) -> str:
        for wrong, correct in self.dictionary.items():
            text = re.sub(re.escape(wrong), correct, text, flags=re.IGNORECASE)
        return text

    # -- LLM helpers -------------------------------------------------------

    def _llm_call(self, system: str, user: str) -> str | None:
        """Call Ollama via OpenAI-compatible API. Returns None if unavailable."""
        try:
            response = self.llm_client.chat.completions.create(
                model=OLLAMA_MODEL,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=0.1,
            )
            return response.choices[0].message.content.strip()
        except (APIConnectionError, ConnectionError, Exception):
            return None

    # -- Pipeline stages ---------------------------------------------------

    def clean_and_extract(self, text: str) -> tuple[str, list[str]]:
        """Clean text and extract actions in a single LLM call."""
        system = (
            "You are a transcription post-processor. You receive raw speech-to-text output.\n"
            "Do two things:\n"
            "1. CLEAN: Remove filler words (um, uh, like, you know, basically, sort of, I mean). "
            "Fix punctuation and capitalisation. Keep the original meaning — do not rewrite or summarise.\n"
            "2. ACTIONS: Extract any action items, todos, or commitments mentioned.\n\n"
            "Respond in EXACTLY this format:\n"
            "CLEANED: <the cleaned text>\n"
            "ACTIONS:\n"
            "- <action 1>\n"
            "- <action 2>\n\n"
            "If there are no actions, write:\n"
            "ACTIONS:\n"
            "- NONE"
        )
        result = self._llm_call(system, text)
        if result is None:
            return text, []
        return self._parse_clean_and_extract(result, text)

    def _parse_clean_and_extract(self, result: str, original: str) -> tuple[str, list[str]]:
        cleaned = original
        actions = []

        cleaned_match = re.search(r"CLEANED:\s*(.+?)(?=\nACTIONS:|\Z)", result, re.DOTALL)
        if cleaned_match:
            cleaned = cleaned_match.group(1).strip()

        actions_match = re.search(r"ACTIONS:\s*\n((?:- .+\n?)*)", result)
        if actions_match:
            raw_actions = actions_match.group(1).strip()
            for line in raw_actions.split("\n"):
                line = line.strip().lstrip("- ").strip()
                if line and line.upper() != "NONE":
                    actions.append(line)

        return cleaned, actions

    def flag_uncertain_words(self, text: str) -> list[dict]:
        """Ask LLM to flag words that look misheard or nonsensical."""
        system = (
            "You are a transcription reviewer. Look at the text and find words that:\n"
            "- Look like misheard proper nouns (names, companies, products)\n"
            "- Don't make sense in context\n"
            "- Seem like speech-to-text errors\n\n"
            "For each flagged word, respond with one line in this format:\n"
            "WRONG -> SUGGESTED (reason)\n\n"
            "If everything looks correct, respond with exactly: ALL_CLEAR"
        )
        result = self._llm_call(system, text)
        if result is None or "ALL_CLEAR" in result:
            return []
        return self._parse_flags(result)

    def _parse_flags(self, result: str) -> list[dict]:
        flags = []
        for line in result.strip().split("\n"):
            match = re.match(r"(.+?)\s*->\s*(.+?)\s*\((.+?)\)", line.strip())
            if match:
                flags.append({
                    "word": match.group(1).strip(),
                    "suggestion": match.group(2).strip(),
                    "reason": match.group(3).strip(),
                })
        return flags

    def prompt_corrections(self, text: str, flags: list[dict]) -> str:
        """Show a rumps.Window for each flagged word. Must be called from main thread."""
        for flag in flags:
            window = rumps.Window(
                title="Word Correction",
                message=f'"{flag["word"]}" might be wrong.\nReason: {flag["reason"]}',
                default_text=flag["suggestion"],
                ok="Accept",
                cancel="Skip",
            )
            response = window.run()
            if response.clicked:
                correction = response.text.strip()
                if correction:
                    text = re.sub(
                        re.escape(flag["word"]), correction, text, flags=re.IGNORECASE
                    )
                    with self._dict_lock:
                        self.dictionary[flag["word"].lower()] = correction
        if flags:
            self._save_dictionary()
        return text

    # -- Recording ---------------------------------------------------------

    def on_press(self, key):
        if key == keyboard.Key.alt_r and not self.recording:
            self.recording = True
            self.set_status("Recording", "🔴")

            if os.path.exists(RECORDING_PATH):
                os.remove(RECORDING_PATH)
            self.rec_process = subprocess.Popen(
                ["rec", RECORDING_PATH, "rate", "16k", "channels", "1"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

    def on_release(self, key):
        if key == keyboard.Key.alt_r and self.recording:
            self.recording = False
            self.set_status("Processing", "⏳")

            if self.rec_process:
                self.rec_process.send_signal(signal.SIGINT)
                self.rec_process.wait()
                self.rec_process = None

            threading.Thread(target=self.process_recording, daemon=True).start()

    # -- Main pipeline -----------------------------------------------------

    def process_recording(self):
        text = self.transcribe()
        if not text:
            self.set_status("Idle", "🎙️ ")
            return

        self.set_status("Cleaning", "🧹")

        # Stage 1: Clean text and extract actions (1 LLM call)
        cleaned, actions = self.clean_and_extract(text)

        # Stage 2: Flag uncertain words (1 LLM call)
        flags = self.flag_uncertain_words(cleaned)

        # Stage 3: Prompt corrections on main thread if needed
        if flags:
            self._pending_correction = (cleaned, flags, actions)
            rumps.Timer(self._run_corrections, 0.1).start()
            return

        self._finish_pipeline(cleaned, actions)

    def _run_corrections(self, timer):
        """Called on main thread by rumps.Timer to show correction dialogs."""
        timer.stop()
        cleaned, flags, actions = self._pending_correction
        del self._pending_correction
        cleaned = self.prompt_corrections(cleaned, flags)
        # Apply dictionary after corrections for final authority
        cleaned = self.apply_dictionary(cleaned)
        self._finish_pipeline(cleaned, actions)

    def _finish_pipeline(self, text: str, actions: list[str]):
        # Apply dictionary for final authority
        text = self.apply_dictionary(text)

        # Build output
        output = text
        if actions:
            output += "\n\n### Actions\n" + "\n".join(f"- [ ] {a}" for a in actions)

        self.paste_text(output)
        self.save_to_history(text, actions)
        rumps.notification(
            title="Voice-to-Text",
            subtitle="Transcribed",
            message=text[:100],
        )
        self.set_status("Idle", "🎙️ ")

    # -- Transcription -----------------------------------------------------

    def transcribe(self) -> str | None:
        if not os.path.exists(RECORDING_PATH):
            return None

        size = os.path.getsize(RECORDING_PATH)
        duration = size / (16000 * 2)
        if duration < MIN_DURATION:
            return None

        result = subprocess.run(
            ["whisper-cli", "-m", WHISPER_MODEL, "-f", RECORDING_PATH,
             "--no-timestamps", "-nt"],
            capture_output=True, text=True,
        )
        text = result.stdout.strip()

        hallucinations = ["thank you", "thanks for watching", "[blank_audio]",
                          "(silence)", "you", "..."]
        if text.lower() in hallucinations or len(text) < 2:
            return None
        return text

    def paste_text(self, text: str):
        subprocess.run(["pbcopy"], input=text.encode(), check=True)
        subprocess.run([
            "osascript", "-e",
            'tell application "System Events" to keystroke "v" using command down'
        ], check=True)

    def save_to_history(self, text: str, actions: list[str] | None = None):
        today_file = os.path.join(HISTORY_DIR, f"{datetime.now():%Y-%m-%d}.md")
        with open(today_file, "a") as f:
            f.write(f"\n## {datetime.now():%H:%M:%S}\n{text}\n")
            if actions:
                f.write("\n### Actions\n")
                f.write("\n".join(f"- [ ] {a}" for a in actions))
                f.write("\n")


if __name__ == "__main__":
    VoiceToTextApp().run()
