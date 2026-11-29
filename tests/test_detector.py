"""Comprehensive unit and edge-case (ECC) tests for the Fake News Detector."""

from __future__ import annotations

import io
import json
import os
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from fake_news_detector.app import app
from fake_news_detector.cli import main as cli_main
from fake_news_detector.detector import FakeNewsDetector
from fake_news_detector.features import analyse_features
from fake_news_detector.llm_checker import (
    LLMUnavailableError,
    _parse_llm_response,
    check_with_llm,
)
from fake_news_detector.model import _build_pipeline, load_model, predict
from fake_news_detector.preprocessing import clean_text
from fake_news_detector.web_search import search_news


class _FakeHTTPResponse:
    """Minimal context-manager mock for urllib.request.urlopen."""

    def __init__(self, payload: dict) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args) -> None:
        return None


class TestPreprocessing(unittest.TestCase):
    def test_lowercases(self):
        self.assertEqual(clean_text("HELLO WORLD"), clean_text("hello world"))

    def test_removes_urls(self):
        result = clean_text("Check https://example.com for news")
        self.assertNotIn("https", result)
        self.assertNotIn("example", result)

    def test_removes_stopwords(self):
        result = clean_text("this is a test of the system")
        self.assertNotIn("this", result.split())
        self.assertNotIn("is", result.split())

    def test_hyphenated_words_split_cleanly(self):
        result = clean_text("mind-control program")
        self.assertIn("mind", result.split())
        self.assertIn("control", result.split())

    def test_empty_and_none_inputs(self):
        self.assertEqual(clean_text(""), "")
        self.assertEqual(clean_text(None), "")  # type: ignore[arg-type]


class TestFeatures(unittest.TestCase):
    def test_clickbait_detected(self):
        result = analyse_features("SHOCKING: You won't believe this!")
        self.assertTrue(len(result["clickbait_phrases"]) > 0)
        self.assertGreater(result["risk_score"], 0)

    def test_word_boundary_prevents_false_positives(self):
        # "secretary" contains "secret" and "waterproof" contains "proof"
        result = analyse_features(
            "Treasury Secretary presents waterproof budget report"
        )
        self.assertEqual(result["clickbait_phrases"], [])
        self.assertEqual(result["risk_score"], 0)

    def test_emotional_language_returns_full_words(self):
        result = analyse_features("This is outrageous and horrifying news!")
        self.assertIn("outrageous", result["emotional_language"])
        self.assertIn("horrifying", result["emotional_language"])

    def test_clean_headline(self):
        result = analyse_features(
            "Federal Reserve raises interest rates by quarter point"
        )
        self.assertEqual(result["risk_score"], 0)
        self.assertEqual(len(result["credibility_warnings"]), 0)

    def test_excessive_punctuation(self):
        result = analyse_features("This is outrageous!!!")
        self.assertTrue(result["excessive_punctuation"])


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline = load_model()

    def test_pipeline_fit_predict_smoke(self):
        pipe = _build_pipeline(n_samples=10)
        pipe.fit(["mars rover launch nasa", "shocking flat earth proof"], [0, 1])
        self.assertEqual(len(pipe.predict(["nasa mars"])), 1)

    def test_predict_fake(self):
        result = predict(
            "SHOCKING: Secret government mind-control program exposed!",
            self.pipeline,
        )
        self.assertEqual(result["label"], "FAKE")
        self.assertGreater(result["fake_prob"], 0.5)

    def test_predict_real_short_headline(self):
        result = predict(
            "Federal Reserve raises interest rates by quarter point",
            self.pipeline,
        )
        self.assertEqual(result["label"], "REAL")
        self.assertGreater(result["real_prob"], 0.5)


class TestLLMChecker(unittest.TestCase):
    def test_parse_valid_json(self):
        raw = '{"label": "FAKE", "confidence": 0.9, "reasoning": "Sensational", "red_flags": ["clickbait"]}'
        result = _parse_llm_response(raw)
        self.assertEqual(result["label"], "FAKE")
        self.assertEqual(result["confidence"], 0.9)
        self.assertEqual(result["red_flags"], ["clickbait"])

    def test_parse_json_with_code_fences(self):
        raw = '```json\n{"label": "REAL", "confidence": 0.8, "reasoning": "OK", "red_flags": []}\n```'
        result = _parse_llm_response(raw)
        self.assertEqual(result["label"], "REAL")
        self.assertAlmostEqual(result["confidence"], 0.8)

    def test_parse_edge_cases_and_clamping(self):
        raw = '{"label": "fake", "confidence": "not-a-float", "reasoning": null, "red_flags": "single flag"}'
        result = _parse_llm_response(raw)
        self.assertEqual(result["label"], "FAKE")
        self.assertEqual(result["confidence"], 0.5)
        self.assertEqual(result["reasoning"], "")
        self.assertEqual(result["red_flags"], ["single flag"])

    def test_parse_invalid_label_raises(self):
        with self.assertRaises(LLMUnavailableError):
            _parse_llm_response('{"label": "MAYBE", "confidence": 0.5}')

    def test_parse_invalid_json_raises(self):
        with self.assertRaises(LLMUnavailableError):
            _parse_llm_response("{broken json")

    def test_parse_flips_contradictory_real_when_reasoning_concludes_fake(self):
        raw = json.dumps({
            "reasoning": "CSK won IPL 2023, so the claim is factually incorrect.",
            "red_flags": ["Wrong year"],
            "label": "REAL",
            "confidence": 0.95,
        })
        result = _parse_llm_response(raw)
        self.assertEqual(result["label"], "FAKE")

    def test_parse_keeps_real_when_reasoning_is_consistent(self):
        raw = json.dumps({
            "reasoning": "Official IPL records confirm CSK won the 2023 season.",
            "red_flags": [],
            "label": "REAL",
            "confidence": 0.98,
        })
        result = _parse_llm_response(raw)
        self.assertEqual(result["label"], "REAL")

    def test_parse_does_not_false_flip_real_reporting_a_false_rumor(self):
        raw = json.dumps({
            "reasoning": "The article accurately reports that the viral accusation against the mayor is fabricated.",
            "red_flags": [],
            "label": "REAL",
            "confidence": 0.94,
        })
        result = _parse_llm_response(raw)
        self.assertEqual(result["label"], "REAL")

    def test_request_sends_reasoning_first_schema_and_thinking_config(self):
        ok_payload = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": '{"reasoning": "CSK won IPL 2023.", "red_flags": ["Wrong winner"], "label": "FAKE", "confidence": 1.0}'
                            }
                        ]
                    }
                }
            ]
        }
        captured = {}

        def fake_open(req, timeout=None):
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeHTTPResponse(ok_payload)

        with patch(
            "fake_news_detector.llm_checker.urllib_request.urlopen",
            side_effect=fake_open,
        ):
            res = check_with_llm("KKR won 2023 IPL Season", api_key="test-key", use_web_search=False)

        self.assertEqual(res["label"], "FAKE")
        gen_cfg = captured["body"]["generationConfig"]
        self.assertEqual(
            gen_cfg["responseSchema"]["propertyOrdering"],
            ["reasoning", "red_flags", "label", "confidence"],
        )
        self.assertIn("thinkingConfig", gen_cfg)

    def test_missing_key_raises(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(LLMUnavailableError):
                check_with_llm("Test headline")

    def test_concatenates_split_parts_and_skips_thought_parts(self):
        payload = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "thinking internally...", "thought": True},
                            {"text": '{"label": "RE'},
                            {"text": 'AL", "confidence": 0.91, "reasoning": "Verified.", "red_flags": []}'},
                        ]
                    }
                }
            ]
        }
        with patch(
            "fake_news_detector.llm_checker.urllib_request.urlopen",
            return_value=_FakeHTTPResponse(payload),
        ):
            res = check_with_llm("NASA launches rover", api_key="test-key", use_web_search=False)
        self.assertEqual(res["label"], "REAL")
        self.assertAlmostEqual(res["confidence"], 0.91)

    def test_503_falls_back_to_secondary_gemini_model(self):
        ok_payload = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": '{"label": "FAKE", "confidence": 0.95, "reasoning": "Hoax.", "red_flags": ["flat earth"]}'
                            }
                        ]
                    }
                }
            ]
        }
        err_503 = HTTPError(
            url="https://example.com",
            code=503,
            msg="Service Unavailable",
            hdrs=None,  # type: ignore[arg-type]
            fp=None,
        )
        with patch(
            "fake_news_detector.llm_checker.urllib_request.urlopen",
            side_effect=[err_503, _FakeHTTPResponse(ok_payload)],
        ) as mock_open:
            res = check_with_llm("Earth is flat", api_key="test-key", use_web_search=False)
        self.assertEqual(mock_open.call_count, 2)
        self.assertEqual(res["label"], "FAKE")
        self.assertEqual(res["model"], "gemini-flash-lite-latest")

    def test_offline_urlerror_aborts_immediately(self):
        with patch(
            "fake_news_detector.llm_checker.urllib_request.urlopen",
            side_effect=URLError("nodename nor servname provided"),
        ) as mock_open:
            with self.assertRaises(LLMUnavailableError):
                check_with_llm("Test headline", api_key="test-key", use_web_search=False)
        self.assertEqual(mock_open.call_count, 1)

    def test_web_search_returns_empty_list_when_offline(self):
        with patch(
            "fake_news_detector.web_search.urllib_request.urlopen",
            side_effect=URLError("offline"),
        ):
            self.assertEqual(search_news("Google announced Neon model"), [])


class TestDetector(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = FakeNewsDetector()

    def test_empty_input_raises(self):
        with self.assertRaises(ValueError):
            self.detector.analyse("   ")

    def test_llm_first_when_available(self):
        mock_res = {
            "label": "REAL",
            "confidence": 0.93,
            "reasoning": "Consistent with official announcements.",
            "red_flags": [],
            "model": "gemini-4-hydrogen",
        }
        with patch("fake_news_detector.detector.check_with_llm", return_value=mock_res):
            result = self.detector.analyse("NASA launches Mars rover")
        self.assertEqual(result["method"], "llm")
        self.assertEqual(result["prediction"]["label"], "REAL")
        self.assertIn("gemini-4-hydrogen", result["verdict"])

    def test_fallback_to_local_ml_when_offline(self):
        with patch(
            "fake_news_detector.detector.check_with_llm",
            side_effect=LLMUnavailableError("Network error: offline"),
        ):
            result = self.detector.analyse(
                "BREAKING: Aliens have made contact with world leaders!!"
            )
        self.assertEqual(result["method"], "local_ml")
        self.assertEqual(result["prediction"]["label"], "FAKE")
        verdict_upper = result["verdict"].upper()
        self.assertTrue("RISK" in verdict_upper or "SUSPICIOUS" in verdict_upper)

    def test_force_local_skips_llm(self):
        with patch("fake_news_detector.detector.check_with_llm") as mock_llm:
            result = self.detector.analyse(
                "Federal Reserve raises interest rates by quarter point",
                force_local=True,
            )
        mock_llm.assert_not_called()
        self.assertEqual(result["method"], "local_ml")


class TestWebAPIAndCLI(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_index_page_renders(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Fake News Detector", resp.data)
        self.assertIn(b"/api/analyse", resp.data)

    def test_health_endpoint(self):
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["status"], "ok")

    def test_analyse_invalid_payloads_return_400(self):
        for payload in ({}, {"text": ""}, {"text": "   "}, {"text": None}, {"text": 123}):
            resp = self.client.post("/api/analyse", json=payload)
            self.assertEqual(resp.status_code, 400, f"Failed for payload={payload}")

    def test_cli_local_json_output(self):
        buf = io.StringIO()
        with patch.dict(os.environ, {"GEMINI_API_KEY": "dummy-key"}):
            with patch("sys.stdout", buf):
                cli_main(["predict", "--local", "--json", "NASA launches Mars rover"])
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["method"], "local_ml")
        self.assertIn(parsed["prediction"]["label"], ("REAL", "FAKE"))


if __name__ == "__main__":
    unittest.main()
