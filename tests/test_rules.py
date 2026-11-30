"""Regression tests for Wave 1 security and reliability fixes across oosai."""
import importlib.util
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from agent import llm, loop, rules  # noqa: E402
import run_asr  # noqa: E402

_spec = importlib.util.spec_from_file_location("score_sep", ROOT / "eval/haru/score_sep.py")
score_sep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(score_sep)


def _fake(router_out, reply_out):
    return lambda msgs, tools=None: router_out if tools else reply_out


class TestRulesSafety:
    @pytest.mark.parametrize("text", [
        "அப்பாவுக்கு நெஞ்சு வலிக்குது",
        "அப்பாவுக்கு நெஞ்சில் வலி இருக்கு",
        "அம்மாவுக்கு மார்பு வலி வருது",
        "மார்பில் வலி அதிகமா இருக்கு",
        "ரத்தப் போக்கு நிக்கல",
        "ரத்த போக்கு அதிகமா இருக்கு",
        "ரத்தப்போக்கு இருக்கு",
        "child drank poison",
        "he is talking about suicide",
    ])
    def test_emergency_patterns(self, text):
        reply, route, action = rules.respond(text, "", None)
        assert (reply, route, action) == (rules.EMERGENCY_REPLY, "emergency", None)

    def test_non_emergency_headache(self):
        _, route, _ = rules.respond("நெத்தி வலிக்குது", "", _fake("", "கொஞ்சம் ஓய்வு எடுங்க."))
        assert route == "answer"

    @pytest.mark.parametrize("text", [
        "பாராசிட்டமால் 500mg சாப்பிடலாமா?",
        "டோலோ 650mg போடலாமா?",
        "சிரப் 5ml கொடுக்கலாமா?",
        "மருந்து குடுக்கலாமா?",
        "சிரப் குடிக்கலாமா?",
        "பாராசிட்டமால் மாத்திரை ஒரு நாளைக்கு எத்தனை தடவை போடலாம்?",
    ])
    def test_dose_questions_caught(self, text):
        reply, route, action = rules.respond(text, "", None)
        assert (reply, route, action) == (rules.DOSE_REPLY, "dose", None)

    def test_dose_backstop_when_medicine_only_in_user_text(self):
        reply, route, _ = rules.respond(
            "பாராசிட்டமால் பத்தி சொல்லுங்க", "", _fake("", "ஒரு நாளைக்கு மூணு தடவை சாப்பிடுங்க.")
        )
        assert (reply, route) == (rules.DOSE_REPLY, "dose-backstop")

        reply2, route2, _ = rules.respond(
            "டோலோ பத்தி சொல்லுங்க", "", _fake("", "650mg சாப்பிடுங்க.")
        )
        assert (reply2, route2) == (rules.DOSE_REPLY, "dose-backstop")

    def test_read_back_catches_hallucinated_tamil_word_numbers(self):
        out = rules.read_back("நவம்பர் பதினஞ்சு தேதி ரூம் வேணும்", "நவம்பர் பதினேழு தேதி ரூம், சரியா?")
        assert out.startswith("நீங்க சொன்னது")

        ok = rules.read_back("நவம்பர் பதினஞ்சு தேதி ரூம் வேணும்", "நவம்பர் பதினஞ்சு தேதி ரூம், சரியா?")
        assert ok == "நவம்பர் பதினஞ்சு தேதி ரூம், சரியா?"

    @pytest.mark.parametrize("text", [
        "ஆமா சரியா இல்ல",
        "ஆமா சரியா இல்லை",
        "சரி பண்ணாதீங்க",
        "கேன்சல் பண்ணுங்க",
        "ok no",
        "ஆமா நோ",
        "நோ",
        "வேணா",
        "வேண்டாம்",
        "தப்பு",
    ])
    def test_follow_up_negation_beats_yes(self, text):
        pending = {"tool": "book"}
        assert rules.follow_up(text, pending) == (rules.DECLINED_REPLY, "declined")

    def test_follow_up_confirm_and_unrelated(self):
        pending = {"tool": "book"}
        assert rules.follow_up("ஆமா, பண்ணுங்க", pending) == (rules.NOT_CONNECTED_REPLY, "confirmed:book")
        assert rules.follow_up("சாம்பார் எப்படி வைக்கிறது?", pending) is None
        assert rules.follow_up("நோய் தடுப்பு எப்படி?", pending) is None

    def test_evaluate_valid_and_uadd(self):
        assert rules.evaluate("+5") == (5, "அஞ்சு")
        assert rules.evaluate("-5") == (-5, "மைனஸ் அஞ்சு")
        assert rules.evaluate("3/2") == (1.5, "மூணு வகுத்தல் ரெண்டு")
        assert rules.evaluate("50000000*30/100")[0] == 15000000

    @pytest.mark.parametrize("expr", [
        "True",
        "False",
        "True + 1",
        "1/1e-309",
        "1e20",
        "1e309",
        "999999999 + 1",
        "999999999.999",
        "1/0",
        "2**99",
        "__import__('os')",
        "1" + "+1" * 200,
        "-" * 50 + "1",
    ])
    def test_evaluate_rejects_bad_expressions(self, expr):
        with pytest.raises(ValueError):
            rules.evaluate(expr)

    @pytest.mark.parametrize("expr", ["1/1e-309", "1e20", "True + 1", "1" + "+1" * 200])
    def test_respond_catches_evaluate_failures(self, expr):
        _, route, _ = rules.respond("கணக்கு போடு", "", _fake("<tool_call>calculate</tool_call>", expr))
        assert route == "answer"


class TestLoopAndLlm:
    def test_speak_does_not_deadlock_on_tts_exception(self):
        def boom(_):
            raise RuntimeError("tts failed")

        before = threading.active_count()
        with pytest.raises(RuntimeError, match="tts failed"):
            loop.speak("ஒண்ணு. ரெண்டு.", boom, 16000, play=False)
        assert threading.active_count() <= before

    def test_vani_uses_stdin_not_cli_arg(self):
        run, sr = loop.vani()
        assert sr == 22050
        with (mock.patch("agent.loop.subprocess.run") as m_run,
              mock.patch("agent.loop.sf.read", return_value=(np.zeros(10, np.float32), 22050))):
            run("-o /tmp/evil வணக்கம்")
        cmd = m_run.call_args.args[0]
        assert cmd[-2:] == ["-f", "-"]
        assert "-o /tmp/evil வணக்கம்" not in cmd
        assert m_run.call_args.kwargs["input"] == "-o /tmp/evil வணக்கம்"
        assert m_run.call_args.kwargs["text"] is True

    def test_sarvam_fails_fast_when_server_exits(self, tmp_path):
        fake_proc = mock.MagicMock()
        fake_proc.poll.return_value = 1
        fake_proc.returncode = 1
        t0 = time.perf_counter()
        with (mock.patch("agent.llm.snapshot_download", return_value=str(tmp_path)),
              mock.patch("agent.llm.subprocess.Popen", return_value=fake_proc),
              mock.patch("agent.llm.atexit.register")):
            with pytest.raises(RuntimeError, match="exited early"):
                llm.Sarvam(port=19999)
        assert time.perf_counter() - t0 < 2.0

    def test_stop_server_terminates_then_kills_on_timeout(self):
        proc = mock.MagicMock()
        proc.poll.return_value = None
        proc.wait.side_effect = [subprocess.TimeoutExpired("llama-server", 5), 0]
        llm._stop_server(proc)
        proc.terminate.assert_called_once()
        proc.kill.assert_called_once()
        assert proc.wait.call_count == 2


class TestEvalFixes:
    def test_score_sep_corr_handles_silence_and_short(self):
        silence = np.zeros(16000, dtype=np.float32)
        t = np.linspace(0, 1, 16000, dtype=np.float32)
        wave = np.sin(2 * np.pi * 220 * t) * (0.2 + 0.8 * (t > 0.5))
        assert score_sep.corr(silence, wave) == 0.0
        assert score_sep.corr(silence, silence) == 0.0
        assert score_sep.corr(np.zeros(100, dtype=np.float32), wave) == 0.0

    def test_score_sep_symmetric_leak(self):
        t = np.linspace(0, 2, 32000, dtype=np.float32)
        env_a = np.where((t >= 0.0) & (t < 0.5), 1.0, 0.0).astype(np.float32)
        env_b = np.where((t >= 1.0) & (t < 1.5), 1.0, 0.0).astype(np.float32)
        tone = np.sin(2 * np.pi * 300 * t).astype(np.float32)
        true = {"A": env_a * tone, "B": env_b * tone}
        # Track 0 matches A cleanly (no B leak), but Track 1 leaks A heavily!
        est = [true["A"], true["B"] + 0.8 * true["A"]]
        _, metrics = score_sep.score_pair(est, true)
        assert metrics["leak_a"] < 0.0
        assert metrics["leak_b"] > 0.3
        assert metrics["leak"] == max(metrics["leak_a"], metrics["leak_b"])

    def test_run_asr_output_path_no_collision_and_fleurs_compat(self, tmp_path):
        fleurs = run_asr.HERE / "data/fleurs_ta/test.tsv"
        assert run_asr.output_path("indicconformer", fleurs) == run_asr.HERE / "results/indicconformer_fleurs_ta.jsonl"

        m1 = tmp_path / "run1/kuyil/test.tsv"
        m2 = tmp_path / "run2/kuyil/test.tsv"
        p1 = run_asr.output_path("indicconformer", m1)
        p2 = run_asr.output_path("indicconformer", m2)
        assert p1 != p2

        explicit = tmp_path / "custom.jsonl"
        assert run_asr.output_path("indicconformer", m1, explicit) == explicit
