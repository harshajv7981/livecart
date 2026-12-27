"""Naming a crop with Gemini: what is sent, what counts as an answer, and what it may cost."""
import io
import json
import re
import urllib.error
from dataclasses import replace

import numpy as np
import pytest

from livecart.bench.match import gemini

CROP = np.arange(40 * 60 * 3, dtype=np.uint8).reshape(40, 60, 3)


def reply(brand="Sony", model="WH-1000XM5", sure=97, status="completed"):
    text = json.dumps({"brand": brand, "model": model, "sure": sure})
    return {"status": status, "steps": [{"type": "thought", "summary": []},
                                        {"type": "model_output", "content": [{"type": "text", "text": text}]}]}


@pytest.fixture
def api(monkeypatch):
    """Google's end: `api.answers` are given in turn (the last one repeats), `api.sent` is what was asked."""
    class Api:
        answers, sent = [reply()], []

        def __call__(self, body):
            self.sent.append(body)
            a = self.answers[min(len(self.sent), len(self.answers)) - 1]
            if isinstance(a, Exception):
                raise a
            return a
    a = Api()
    a.sent = []
    monkeypatch.setattr(gemini, "post", a)
    monkeypatch.setattr(gemini, "picture", lambda crop: b"jpeg")  # Pillow isn't in the test requirements
    monkeypatch.setattr(gemini.time, "sleep", lambda s: None)
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    return a


def http(code):
    return urllib.error.HTTPError("https://x", code, "no", {}, io.BytesIO(b'{"error": {"message": "why"}}'))


def test_a_sure_answer_names_the_crop(api, tmp_path):
    sku = gemini.GeminiMatcher(tmp_path / "a.jsonl").name("headset", CROP)
    assert sku == "lbl_sku_sony_wh1000xm5"
    assert re.fullmatch(r"lbl_sku_[a-z0-9_]{1,64}", sku)


@pytest.mark.parametrize("r", [reply(sure=gemini.MIN_SURE - 1), reply(model=""), reply(brand="", model="")])
def test_an_unsure_or_empty_answer_names_nothing(api, tmp_path, r):
    api.answers = [r]
    assert gemini.GeminiMatcher(tmp_path / "a.jsonl").name("headset", CROP) is None


def test_the_same_product_written_differently_is_one_product():
    want = gemini.sku_of("Apple", "AirPods Max")
    assert {gemini.sku_of("apple", "Apple AirPods Max"), gemini.sku_of("Apple", "Air-Pods Max (USB-C)")} == {want}
    assert gemini.sku_of("Sony", "DualShock 3") != gemini.sku_of("Sony", "DualShock 4")
    assert gemini.sku_of("Sony", "x" * 200) and len(gemini.sku_of("Sony", "x" * 200)) <= 72
    assert gemini.sku_of("DataHand", "DataHand") == "lbl_sku_datahand_datahand"  # named after its maker
    assert gemini.sku_of("소니", "헤드폰") is None  # nothing left to make an id from


def test_it_never_turns_on_google_search_and_asks_google_not_to_keep_the_picture(api, tmp_path):
    gemini.GeminiMatcher(tmp_path / "a.jsonl").name("headset", CROP)
    (body,) = api.sent
    assert "tools" not in body  # Google's terms forbid collecting search results by program
    assert body["store"] is False
    assert [p["type"] for p in body["input"]] == ["text", "image"]
    assert "headset" not in json.dumps(body["input"][0])  # the detector's guess could mislead it


def test_a_picture_is_paid_for_once_even_across_runs(api, tmp_path):
    f = tmp_path / "a.jsonl"
    m = gemini.GeminiMatcher(f)
    first = m.name("headset", CROP)
    assert (m.name("headset", CROP), gemini.GeminiMatcher(f).name("webcam", CROP)) == (first, first)
    assert len(api.sent) == 1
    (row,) = map(json.loads, f.read_text().splitlines())
    assert (row["brand"], row["model"], row["sure"], row["sku"]) == ("Sony", "WH-1000XM5", 97, first)
    m.name("headset", CROP[::-1])
    assert len(api.sent) == 2


def test_a_changed_question_does_not_reuse_old_answers(api, tmp_path, monkeypatch):
    f = tmp_path / "a.jsonl"
    before = gemini.GeminiMatcher(f)
    before.name("headset", CROP)
    monkeypatch.setattr(gemini, "QUESTION", "something else")
    after = gemini.GeminiMatcher(f)
    after.name("headset", CROP)
    assert len(api.sent) == 2 and before.sha256 != after.sha256


def test_a_run_stops_at_its_spending_limit(api, tmp_path, monkeypatch):
    monkeypatch.setattr(gemini, "MAX_NEW", 2)
    m = gemini.GeminiMatcher(tmp_path / "a.jsonl")
    for i in range(2):
        m.name("headset", CROP + i)
    with pytest.raises(RuntimeError, match="2 new pictures"):
        m.name("headset", CROP + 9)
    assert len(api.sent) == 2


def test_a_busy_server_is_tried_again_but_a_refused_key_is_not(api, tmp_path):
    api.answers = [http(429), urllib.error.URLError("down"), reply()]
    assert gemini.GeminiMatcher(tmp_path / "a.jsonl").name("headset", CROP)
    api.answers, api.sent = [http(403)], []
    with pytest.raises(RuntimeError, match="403.*why"):
        gemini.GeminiMatcher(tmp_path / "b.jsonl").name("headset", CROP)
    assert len(api.sent) == 1


@pytest.mark.parametrize("r", [reply(status="incomplete"), {"status": "completed", "steps": []}, reply(sure="high")])
def test_a_broken_answer_is_an_error_and_is_not_saved(api, tmp_path, r):
    api.answers = [r]
    f = tmp_path / "a.jsonl"
    with pytest.raises(RuntimeError, match="Gemini"):
        gemini.GeminiMatcher(f).name("headset", CROP)
    assert not f.exists() or f.read_text() == ""


def test_without_a_key_it_says_so_before_any_video_is_read(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        gemini.GeminiMatcher(tmp_path / "a.jsonl")


def test_the_pipeline_takes_its_names_from_gemini_and_repeats_exactly(api, tmp_path, monkeypatch, gear_recording):
    from livecart.bench.common import canonical
    from livecart.bench.harness.refpipe import __main__ as cli
    from livecart.bench.harness.refpipe import pipeline as P
    from livecart.bench.harness.refpipe.detector import make_detector

    from .conftest import labels_of

    def blind(cfg, ctx):
        det = make_detector(cfg, ctx)
        see = det.detect
        det.detect = lambda frame: [replace(d, sku_id=None) for d in see(frame)]
        return det
    monkeypatch.setattr(P, "make_detector", blind)
    (tmp_path / "c.json").write_text('{"detector": {"kind": "synth_colour"}, "tracker": {"kind": "iou"}}')
    args = [str(gear_recording), "--labels", str(labels_of(gear_recording)), "--config", str(tmp_path / "c.json"),
            "--code-version", "0" * 40, "--gemini", str(tmp_path / "a.jsonl")]
    cli.main([*args, "--out", str(tmp_path / "1")])
    paid = len(api.sent)
    cli.main([*args, "--out", str(tmp_path / "2")])
    assert 0 < paid == len(api.sent)
    logs = [(tmp_path / d / "events.jsonl").read_bytes() for d in "12"]
    assert logs[0] == logs[1]
    done = [e for e in canonical.read_jsonl(tmp_path / "1" / "events.jsonl")[1:] if e["to"] == "RESOLVED"]
    assert {e["sku"] for e in done if e["kind"] == "product"} == {"lbl_sku_sony_wh1000xm5"}
    with pytest.raises(SystemExit):
        cli.main([*args, "--catalog", "x", "--out", str(tmp_path / "3")])
