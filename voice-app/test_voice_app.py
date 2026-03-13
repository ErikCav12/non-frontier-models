"""
Tests for voice-app — covers all verification requirements.

Run with: uv run pytest test_voice_app.py -v
"""

import json
import os
import plistlib
import signal
import subprocess
import tempfile
from datetime import datetime
from unittest.mock import MagicMock, patch, call, PropertyMock

import pytest
from pynput import keyboard

# Patch rumps before importing voice_app so it can be imported without NSApplication.
import rumps

with patch.object(rumps, "App", object), \
     patch("rumps.clicked", lambda x: lambda f: f), \
     patch("rumps.notification"), \
     patch("rumps.Window"), \
     patch("rumps.Timer"):
    import voice_app
    from voice_app import VoiceToTextApp


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def app():
    """Create a VoiceToTextApp with rumps and LLM internals stubbed out."""
    with patch.object(rumps.App, "__init__", return_value=None), \
         patch("pynput.keyboard.Listener"), \
         patch("voice_app.OpenAI"):
        obj = VoiceToTextApp.__new__(VoiceToTextApp)
        obj.recording = False
        obj.rec_process = None
        obj.title = "🎙️ "
        status_item = MagicMock()
        status_item.title = "Status: Idle"
        obj.status_item = status_item
        obj.llm_client = MagicMock()
        obj.dictionary = {}
        obj._dict_lock = __import__("threading").Lock()
    return obj


@pytest.fixture
def history_dir(tmp_path):
    """Temporarily redirect HISTORY_DIR to an isolated temp directory."""
    original = voice_app.HISTORY_DIR
    voice_app.HISTORY_DIR = str(tmp_path)
    yield tmp_path
    voice_app.HISTORY_DIR = original


@pytest.fixture
def recording_file(tmp_path):
    """Temporarily redirect RECORDING_PATH to a temp file."""
    original = voice_app.RECORDING_PATH
    path = str(tmp_path / "voice_recording.wav")
    voice_app.RECORDING_PATH = path
    yield path
    voice_app.RECORDING_PATH = original


@pytest.fixture
def dictionary_file(tmp_path):
    """Temporarily redirect DICTIONARY_PATH to a temp file."""
    original = voice_app.DICTIONARY_PATH
    path = str(tmp_path / "dictionary.json")
    voice_app.DICTIONARY_PATH = path
    yield path
    voice_app.DICTIONARY_PATH = original


def _mock_llm_response(content: str):
    """Create a mock OpenAI chat completion response."""
    mock = MagicMock()
    mock.choices = [MagicMock()]
    mock.choices[0].message.content = content
    return mock


# ---------------------------------------------------------------------------
# 1. Audio records only while the hotkey is held down
# ---------------------------------------------------------------------------

class TestHotkeyRecording:
    """Verify recording starts on Right Alt press and stops on release."""

    @patch("voice_app.subprocess.Popen")
    def test_press_right_alt_starts_recording(self, mock_popen, app):
        app.on_press(keyboard.Key.alt_r)

        assert app.recording is True
        mock_popen.assert_called_once()
        args = mock_popen.call_args[0][0]
        assert args[0] == "rec"

    @patch("voice_app.subprocess.Popen")
    def test_press_other_key_does_not_record(self, mock_popen, app):
        app.on_press(keyboard.Key.alt_l)

        assert app.recording is False
        mock_popen.assert_not_called()

    @patch("voice_app.threading.Thread")
    def test_release_right_alt_stops_recording(self, mock_thread, app):
        mock_proc = MagicMock()
        app.recording = True
        app.rec_process = mock_proc

        app.on_release(keyboard.Key.alt_r)

        assert app.recording is False
        mock_proc.send_signal.assert_called_once_with(signal.SIGINT)
        mock_proc.wait.assert_called_once()
        assert app.rec_process is None

    @patch("voice_app.subprocess.Popen")
    def test_double_press_ignored_while_already_recording(self, mock_popen, app):
        app.recording = True
        app.on_press(keyboard.Key.alt_r)

        mock_popen.assert_not_called()

    @patch("voice_app.threading.Thread")
    def test_release_without_press_is_noop(self, mock_thread, app):
        app.on_release(keyboard.Key.alt_r)

        assert app.recording is False
        mock_thread.assert_not_called()


# ---------------------------------------------------------------------------
# 2. Transcription uses whisper.cpp locally (no cloud calls)
# ---------------------------------------------------------------------------

class TestLocalTranscription:
    """Verify transcription calls whisper-cli with a local model file."""

    @patch("voice_app.subprocess.run")
    def test_transcribe_calls_whisper_cli(self, mock_run, app, recording_file):
        with open(recording_file, "wb") as f:
            f.write(b"\x00" * 32000)

        mock_run.return_value = MagicMock(stdout="Hello world")

        result = app.transcribe()

        assert result == "Hello world"
        cmd = mock_run.call_args[0][0]
        assert cmd[0] == "whisper-cli"
        assert "-m" in cmd
        model_idx = cmd.index("-m") + 1
        model_path = cmd[model_idx]
        assert model_path.startswith("/"), "Model must be a local file path"
        assert "http" not in model_path, "Must not call a cloud endpoint"

    @patch("voice_app.subprocess.run")
    def test_transcribe_uses_configured_model(self, mock_run, app, recording_file):
        with open(recording_file, "wb") as f:
            f.write(b"\x00" * 32000)

        mock_run.return_value = MagicMock(stdout="test")
        app.transcribe()

        cmd = mock_run.call_args[0][0]
        model_idx = cmd.index("-m") + 1
        assert cmd[model_idx] == voice_app.WHISPER_MODEL


# ---------------------------------------------------------------------------
# 3. Text pastes at the current cursor position in any app
# ---------------------------------------------------------------------------

class TestPasteText:
    """Verify text is copied to clipboard then pasted via Cmd+V."""

    @patch("voice_app.subprocess.run")
    def test_paste_copies_to_clipboard_then_simulates_cmd_v(self, mock_run, app):
        app.paste_text("Hello world")

        assert mock_run.call_count == 2

        pbcopy_call = mock_run.call_args_list[0]
        assert pbcopy_call[0][0] == ["pbcopy"]
        assert pbcopy_call[1]["input"] == b"Hello world"

        osascript_call = mock_run.call_args_list[1]
        cmd = osascript_call[0][0]
        assert cmd[0] == "osascript"
        assert "keystroke" in cmd[2]
        assert "command down" in cmd[2]


# ---------------------------------------------------------------------------
# 4. All transcriptions saved to ~/.voice-history/YYYY-MM-DD.md
# ---------------------------------------------------------------------------

class TestHistorySaving:
    """Verify transcriptions are appended to a date-stamped markdown file."""

    def test_save_creates_daily_file(self, app, history_dir):
        app.save_to_history("Test transcription")

        today = datetime.now().strftime("%Y-%m-%d")
        expected_file = history_dir / f"{today}.md"
        assert expected_file.exists()

    def test_save_content_has_timestamp_and_text(self, app, history_dir):
        app.save_to_history("Hello from test")

        today = datetime.now().strftime("%Y-%m-%d")
        content = (history_dir / f"{today}.md").read_text()
        assert "Hello from test" in content
        assert "##" in content

    def test_multiple_saves_append_to_same_file(self, app, history_dir):
        app.save_to_history("First")
        app.save_to_history("Second")

        today = datetime.now().strftime("%Y-%m-%d")
        content = (history_dir / f"{today}.md").read_text()
        assert "First" in content
        assert "Second" in content

    def test_filename_matches_yyyy_mm_dd_format(self, app, history_dir):
        app.save_to_history("Check filename")

        files = list(history_dir.glob("*.md"))
        assert len(files) == 1
        name = files[0].stem
        datetime.strptime(name, "%Y-%m-%d")

    def test_save_with_actions(self, app, history_dir):
        app.save_to_history("Meeting notes", actions=["Book room", "Send agenda"])

        today = datetime.now().strftime("%Y-%m-%d")
        content = (history_dir / f"{today}.md").read_text()
        assert "Meeting notes" in content
        assert "### Actions" in content
        assert "- [ ] Book room" in content
        assert "- [ ] Send agenda" in content

    def test_save_without_actions_has_no_actions_section(self, app, history_dir):
        app.save_to_history("Just text")

        today = datetime.now().strftime("%Y-%m-%d")
        content = (history_dir / f"{today}.md").read_text()
        assert "Just text" in content
        assert "### Actions" not in content


# ---------------------------------------------------------------------------
# 5. LaunchAgent starts the app on login
# ---------------------------------------------------------------------------

class TestLaunchAgent:
    """Verify the plist is correctly configured."""

    PLIST_PATH = os.path.expanduser(
        "~/Library/LaunchAgents/com.voicetotext.plist"
    )

    @pytest.fixture
    def plist(self):
        with open(self.PLIST_PATH, "rb") as f:
            return plistlib.load(f)

    def test_plist_exists(self):
        assert os.path.exists(self.PLIST_PATH), "LaunchAgent plist not found"

    def test_run_at_load_enabled(self, plist):
        assert plist["RunAtLoad"] is True

    def test_keep_alive_enabled(self, plist):
        assert plist["KeepAlive"] is True

    def test_program_arguments_use_uv(self, plist):
        args = plist["ProgramArguments"]
        assert "uv" in args[0]
        assert "run" in args
        assert "python" in args

    def test_program_arguments_point_to_voice_app(self, plist):
        args = plist["ProgramArguments"]
        script = args[-1]
        assert script.endswith("voice_app.py")
        assert os.path.exists(script), f"Script not found: {script}"

    def test_working_directory_exists(self, plist):
        wd = plist["WorkingDirectory"]
        assert os.path.isdir(wd), f"Working directory not found: {wd}"

    def test_label_is_set(self, plist):
        assert plist["Label"] == "com.voicetotext"


# ---------------------------------------------------------------------------
# 6. Menu bar icon shows idle vs recording vs processing vs cleaning
# ---------------------------------------------------------------------------

class TestMenuBarStatus:
    """Verify icon/status transitions through all states."""

    def test_initial_state_is_idle(self, app):
        assert "🎙️" in app.title

    @patch("voice_app.subprocess.Popen")
    def test_recording_shows_red_circle(self, mock_popen, app):
        app.on_press(keyboard.Key.alt_r)

        assert app.title == "🔴"
        assert "Recording" in app.status_item.title

    @patch("voice_app.threading.Thread")
    def test_processing_shows_hourglass(self, mock_thread, app):
        app.recording = True
        app.rec_process = MagicMock()

        app.on_release(keyboard.Key.alt_r)

        assert app.title == "⏳"
        assert "Processing" in app.status_item.title

    def test_cleaning_shows_broom(self, app):
        app.set_status("Cleaning", "🧹")

        assert app.title == "🧹"
        assert "Cleaning" in app.status_item.title

    @patch("voice_app.rumps.notification")
    @patch("voice_app.subprocess.run")
    def test_returns_to_idle_after_finish_pipeline(self, mock_run, mock_notif, app):
        app._finish_pipeline("Hello", [])

        assert "🎙️" in app.title
        assert "Idle" in app.status_item.title

    def test_returns_to_idle_when_transcription_is_none(self, app, recording_file):
        app.process_recording()

        assert "🎙️" in app.title
        assert "Idle" in app.status_item.title


# ---------------------------------------------------------------------------
# 7. Short recordings (<0.5s) are ignored
# ---------------------------------------------------------------------------

class TestShortRecordingFilter:
    """Verify recordings shorter than MIN_DURATION are discarded."""

    def test_recording_under_half_second_returns_none(self, app, recording_file):
        with open(recording_file, "wb") as f:
            f.write(b"\x00" * 9600)

        result = app.transcribe()
        assert result is None

    @patch("voice_app.subprocess.run")
    def test_recording_at_exactly_half_second_is_processed(self, mock_run, app, recording_file):
        with open(recording_file, "wb") as f:
            f.write(b"\x00" * 16000)

        mock_run.return_value = MagicMock(stdout="Valid text here")
        result = app.transcribe()
        assert result == "Valid text here"

    def test_missing_recording_file_returns_none(self, app, recording_file):
        result = app.transcribe()
        assert result is None

    def test_empty_file_returns_none(self, app, recording_file):
        with open(recording_file, "wb") as f:
            pass

        result = app.transcribe()
        assert result is None


# ---------------------------------------------------------------------------
# 8. Silent recordings (whisper hallucinations) are filtered out
# ---------------------------------------------------------------------------

class TestHallucinationFilter:
    """Verify common Whisper hallucination strings are discarded."""

    HALLUCINATIONS = [
        "Thank you",
        "thank you",
        "Thanks for watching",
        "thanks for watching",
        "[BLANK_AUDIO]",
        "(silence)",
        "You",
        "you",
        "...",
    ]

    @pytest.mark.parametrize("hallucination", HALLUCINATIONS)
    @patch("voice_app.subprocess.run")
    def test_hallucination_filtered(self, mock_run, hallucination, app, recording_file):
        with open(recording_file, "wb") as f:
            f.write(b"\x00" * 32000)

        mock_run.return_value = MagicMock(stdout=hallucination)

        result = app.transcribe()
        assert result is None, f"Should have filtered: {hallucination!r}"

    @patch("voice_app.subprocess.run")
    def test_single_character_filtered(self, mock_run, app, recording_file):
        with open(recording_file, "wb") as f:
            f.write(b"\x00" * 32000)

        mock_run.return_value = MagicMock(stdout="a")
        assert app.transcribe() is None

    @patch("voice_app.subprocess.run")
    def test_empty_output_filtered(self, mock_run, app, recording_file):
        with open(recording_file, "wb") as f:
            f.write(b"\x00" * 32000)

        mock_run.return_value = MagicMock(stdout="")
        assert app.transcribe() is None

    @patch("voice_app.subprocess.run")
    def test_legitimate_text_passes_filter(self, mock_run, app, recording_file):
        with open(recording_file, "wb") as f:
            f.write(b"\x00" * 32000)

        mock_run.return_value = MagicMock(stdout="Schedule a meeting for tomorrow at 3pm")
        result = app.transcribe()
        assert result == "Schedule a meeting for tomorrow at 3pm"

    @patch("voice_app.subprocess.run")
    def test_whitespace_only_filtered(self, mock_run, app, recording_file):
        with open(recording_file, "wb") as f:
            f.write(b"\x00" * 32000)

        mock_run.return_value = MagicMock(stdout="   \n  ")
        assert app.transcribe() is None


# ---------------------------------------------------------------------------
# 9. Text cleaning and action extraction (single LLM call)
# ---------------------------------------------------------------------------

class TestCleanAndExtract:
    """Verify text cleaning removes fillers and actions are extracted."""

    def test_parses_clean_text_and_actions(self, app):
        llm_output = (
            "CLEANED: I need to book a dentist appointment tomorrow.\n"
            "ACTIONS:\n"
            "- Book dentist appointment tomorrow"
        )
        app.llm_client.chat.completions.create.return_value = _mock_llm_response(llm_output)

        cleaned, actions = app.clean_and_extract("Um I need to like book a dentist appointment tomorrow")

        assert cleaned == "I need to book a dentist appointment tomorrow."
        assert actions == ["Book dentist appointment tomorrow"]

    def test_parses_no_actions(self, app):
        llm_output = (
            "CLEANED: The weather is nice today.\n"
            "ACTIONS:\n"
            "- NONE"
        )
        app.llm_client.chat.completions.create.return_value = _mock_llm_response(llm_output)

        cleaned, actions = app.clean_and_extract("Um the weather is like nice today")

        assert cleaned == "The weather is nice today."
        assert actions == []

    def test_parses_multiple_actions(self, app):
        llm_output = (
            "CLEANED: Send the report to Sarah and book the meeting room for Friday.\n"
            "ACTIONS:\n"
            "- Send report to Sarah\n"
            "- Book meeting room for Friday"
        )
        app.llm_client.chat.completions.create.return_value = _mock_llm_response(llm_output)

        cleaned, actions = app.clean_and_extract("Send the report to Sarah and book the meeting room for Friday")

        assert len(actions) == 2
        assert "Send report to Sarah" in actions
        assert "Book meeting room for Friday" in actions

    def test_returns_original_when_ollama_unavailable(self, app):
        from openai import APIConnectionError
        app.llm_client.chat.completions.create.side_effect = APIConnectionError(request=MagicMock())

        cleaned, actions = app.clean_and_extract("um hello there")

        assert cleaned == "um hello there"
        assert actions == []

    def test_returns_original_on_malformed_llm_output(self, app):
        app.llm_client.chat.completions.create.return_value = _mock_llm_response("gibberish output here")

        cleaned, actions = app.clean_and_extract("original text")

        assert cleaned == "original text"
        assert actions == []


# ---------------------------------------------------------------------------
# 10. Word correction flagging
# ---------------------------------------------------------------------------

class TestFlagUncertainWords:
    """Verify LLM flags misheard words correctly."""

    def test_parses_flagged_words(self, app):
        llm_output = "antropic -> Anthropic (company name)\ncube cuddle -> kubectl (CLI tool)"
        app.llm_client.chat.completions.create.return_value = _mock_llm_response(llm_output)

        flags = app.flag_uncertain_words("I work at antropic and use cube cuddle")

        assert len(flags) == 2
        assert flags[0]["word"] == "antropic"
        assert flags[0]["suggestion"] == "Anthropic"
        assert flags[1]["word"] == "cube cuddle"
        assert flags[1]["suggestion"] == "kubectl"

    def test_all_clear_returns_empty(self, app):
        app.llm_client.chat.completions.create.return_value = _mock_llm_response("ALL_CLEAR")

        flags = app.flag_uncertain_words("Everything looks fine here")

        assert flags == []

    def test_ollama_unavailable_returns_empty(self, app):
        from openai import APIConnectionError
        app.llm_client.chat.completions.create.side_effect = APIConnectionError(request=MagicMock())

        flags = app.flag_uncertain_words("some text")

        assert flags == []

    def test_malformed_output_returns_empty(self, app):
        app.llm_client.chat.completions.create.return_value = _mock_llm_response("I don't see any issues")

        flags = app.flag_uncertain_words("some text")

        assert flags == []


# ---------------------------------------------------------------------------
# 11. Personal dictionary
# ---------------------------------------------------------------------------

class TestDictionary:
    """Verify dictionary load/save and auto-replacement."""

    def test_load_empty_when_no_file(self, app, dictionary_file):
        result = app._load_dictionary()
        assert result == {}

    def test_load_existing_dictionary(self, app, dictionary_file):
        with open(dictionary_file, "w") as f:
            json.dump({"antropic": "Anthropic"}, f)

        result = app._load_dictionary()
        assert result == {"antropic": "Anthropic"}

    def test_save_dictionary(self, app, dictionary_file):
        app.dictionary = {"test": "Test Corp"}
        app._save_dictionary()

        with open(dictionary_file) as f:
            saved = json.load(f)
        assert saved == {"test": "Test Corp"}

    def test_apply_dictionary_replaces_known_terms(self, app):
        app.dictionary = {"antropic": "Anthropic", "cube cuddle": "kubectl"}

        result = app.apply_dictionary("I work at antropic and use cube cuddle daily")

        assert "Anthropic" in result
        assert "kubectl" in result
        assert "antropic" not in result

    def test_apply_dictionary_case_insensitive(self, app):
        app.dictionary = {"antropic": "Anthropic"}

        result = app.apply_dictionary("ANTROPIC is a company")

        assert "Anthropic" in result

    def test_apply_dictionary_no_matches_returns_unchanged(self, app):
        app.dictionary = {"xyz": "abc"}

        result = app.apply_dictionary("Hello world")

        assert result == "Hello world"

    def test_apply_empty_dictionary(self, app):
        app.dictionary = {}

        result = app.apply_dictionary("Hello world")

        assert result == "Hello world"


# ---------------------------------------------------------------------------
# 12. Correction prompt and dictionary learning
# ---------------------------------------------------------------------------

class TestPromptCorrections:
    """Verify correction dialog applies changes and updates dictionary."""

    @patch("voice_app.rumps.Window")
    def test_accepted_correction_applied_to_text(self, mock_window_cls, app):
        mock_response = MagicMock()
        mock_response.clicked = True
        mock_response.text = "Anthropic"
        mock_window_cls.return_value.run.return_value = mock_response

        flags = [{"word": "antropic", "suggestion": "Anthropic", "reason": "company name"}]
        result = app.prompt_corrections("I work at antropic", flags)

        assert "Anthropic" in result
        assert "antropic" not in result

    @patch("voice_app.rumps.Window")
    def test_skipped_correction_leaves_text_unchanged(self, mock_window_cls, app):
        mock_response = MagicMock()
        mock_response.clicked = False
        mock_window_cls.return_value.run.return_value = mock_response

        flags = [{"word": "antropic", "suggestion": "Anthropic", "reason": "company name"}]
        result = app.prompt_corrections("I work at antropic", flags)

        assert result == "I work at antropic"

    @patch("voice_app.rumps.Window")
    def test_correction_saved_to_dictionary(self, mock_window_cls, app, dictionary_file):
        mock_response = MagicMock()
        mock_response.clicked = True
        mock_response.text = "Anthropic"
        mock_window_cls.return_value.run.return_value = mock_response

        flags = [{"word": "antropic", "suggestion": "Anthropic", "reason": "company name"}]
        app.prompt_corrections("I work at antropic", flags)

        assert app.dictionary["antropic"] == "Anthropic"

    @patch("voice_app.rumps.Window")
    def test_multiple_flags_shown_sequentially(self, mock_window_cls, app):
        mock_response = MagicMock()
        mock_response.clicked = True
        mock_response.text = "fixed"
        mock_window_cls.return_value.run.return_value = mock_response

        flags = [
            {"word": "a", "suggestion": "A", "reason": "r1"},
            {"word": "b", "suggestion": "B", "reason": "r2"},
        ]
        app.prompt_corrections("a and b", flags)

        assert mock_window_cls.return_value.run.call_count == 2


# ---------------------------------------------------------------------------
# 13. Full pipeline integration
# ---------------------------------------------------------------------------

class TestPipelineIntegration:
    """Verify the full pipeline from transcription to output."""

    @patch("voice_app.rumps.notification")
    @patch("voice_app.subprocess.run")
    def test_finish_pipeline_pastes_cleaned_text_with_actions(self, mock_run, mock_notif, app):
        app._finish_pipeline("Clean text here", ["Book meeting"])

        pbcopy_call = mock_run.call_args_list[0]
        pasted = pbcopy_call[1]["input"].decode()
        assert "Clean text here" in pasted
        assert "- [ ] Book meeting" in pasted

    @patch("voice_app.rumps.notification")
    @patch("voice_app.subprocess.run")
    def test_finish_pipeline_no_actions_pastes_text_only(self, mock_run, mock_notif, app):
        app._finish_pipeline("Just text", [])

        pbcopy_call = mock_run.call_args_list[0]
        pasted = pbcopy_call[1]["input"].decode()
        assert pasted == "Just text"
        assert "Actions" not in pasted

    @patch("voice_app.rumps.notification")
    @patch("voice_app.subprocess.run")
    def test_finish_pipeline_applies_dictionary(self, mock_run, mock_notif, app):
        app.dictionary = {"antropic": "Anthropic"}

        app._finish_pipeline("I work at antropic", [])

        pbcopy_call = mock_run.call_args_list[0]
        pasted = pbcopy_call[1]["input"].decode()
        assert "Anthropic" in pasted

    @patch("voice_app.rumps.notification")
    @patch("voice_app.subprocess.run")
    def test_finish_pipeline_saves_to_history(self, mock_run, mock_notif, app, history_dir):
        app._finish_pipeline("Saved text", ["Do something"])

        today = datetime.now().strftime("%Y-%m-%d")
        content = (history_dir / f"{today}.md").read_text()
        assert "Saved text" in content
        assert "- [ ] Do something" in content

    @patch("voice_app.rumps.notification")
    @patch("voice_app.subprocess.run")
    def test_finish_pipeline_sends_notification(self, mock_run, mock_notif, app):
        app._finish_pipeline("Notified text", [])

        mock_notif.assert_called_once()
        assert "Notified text" in mock_notif.call_args[1]["message"]

    @patch("voice_app.rumps.notification")
    @patch("voice_app.subprocess.run")
    def test_finish_pipeline_returns_to_idle(self, mock_run, mock_notif, app):
        app._finish_pipeline("Done", [])

        assert "🎙️" in app.title
        assert "Idle" in app.status_item.title


# ---------------------------------------------------------------------------
# 14. Graceful fallback when Ollama is down
# ---------------------------------------------------------------------------

class TestOllamaFallback:
    """Verify the pipeline degrades gracefully when Ollama is unavailable."""

    @patch("voice_app.rumps.Timer")
    @patch("voice_app.rumps.notification")
    @patch("voice_app.subprocess.run")
    def test_full_pipeline_works_without_ollama(self, mock_run, mock_notif, mock_timer,
                                                 app, recording_file, history_dir):
        with open(recording_file, "wb") as f:
            f.write(b"\x00" * 32000)

        # Whisper returns text
        mock_run.return_value = MagicMock(stdout="Hello world from voice")

        # LLM calls fail
        from openai import APIConnectionError
        app.llm_client.chat.completions.create.side_effect = APIConnectionError(request=MagicMock())

        app.process_recording()

        # Text should still be pasted (raw, uncleaned)
        assert mock_run.call_count >= 2  # whisper + pbcopy + osascript
        # Should not have tried to show correction dialogs
        mock_timer.assert_not_called()
