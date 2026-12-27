"""Name the product in a crop by asking Google's Gemini, for products no photo catalog holds.

    python -m livecart.bench.harness.refpipe REC_DIR --labels DIR --out DIR --config yoloe.json --gemini answers.jsonl

Needs GEMINI_API_KEY from a paid project: Google may use what a free one sends to improve its products.
Each qualified crop leaves this machine for Google, scaled to SIDE. Every answer is kept in the file
given, so a run repeats exactly and no picture is paid for twice; its brand and model are what an
affiliate link is looked up with.

Google Search is left off on purpose. Its terms (https://ai.google.dev/gemini-api/terms, "Grounding
with Google Search") forbid collecting links by program and storing results, so shop links have to
come from the shops.

shortcut: a track that never gets a name is asked about at every qualified crop, one at a time, and each
answer takes seconds; ask about its best 3 crops, away from the frame loop, before running on a live stream.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from .text import _words

API = "https://generativelanguage.googleapis.com/v1beta/interactions"
MODEL = "gemini-3.8-flash"
THINKING = "low"
SIDE = 768  # pixels, longest side
MIN_SURE = 90  # of 100, in Gemini's own words; not measured yet, so nothing says 90 means 90
MAX_NEW = 300  # pictures paid for in one run, so a long video can't run up a bill
TRIES = 4
QUESTION = (
    "This is a crop from a video. Which exact product is the main object? Give the brand, and the full official "
    "model name with its generation or version number, but without colour, size, bundle or shop wording. "
    "Look for printed names, logos and the details that tell similar models apart. "
    "`sure` is the chance out of 100 that brand and model are both exactly right; count a neighbouring "
    "generation or a sibling model as wrong. If you can't tell, leave brand and model empty and give sure 0."
)
SCHEMA = {"type": "object", "required": ["brand", "model", "sure"], "properties": {
    "brand": {"type": "string"}, "model": {"type": "string"},
    "sure": {"type": "integer", "minimum": 0, "maximum": 100}}}


def sku_of(brand: str, model: str) -> str | None:
    """One id however the name is written: "Apple AirPods Max (USB-C)" and "Air-Pods Max" are the same."""
    b, m = "".join(_words(brand)), "".join(_words(re.sub(r"\(.*?\)", "", model)))
    m = m.removeprefix(b) or m
    return "lbl_sku_" + f"{b}_{m}"[:64] if b and m else None


def picture(crop: np.ndarray) -> bytes:
    from PIL import Image  # livecart/requirements-match.txt

    im = Image.fromarray(crop)
    im.thumbnail((SIDE, SIDE))
    out = io.BytesIO()
    im.save(out, "JPEG", quality=92)
    return out.getvalue()


def post(body: dict) -> dict:
    req = urllib.request.Request(API, json.dumps(body).encode(), {
        "Content-Type": "application/json", "Api-Revision": "2026-05-20",
        "x-goog-api-key": os.environ["GEMINI_API_KEY"]})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def identify(crop: np.ndarray) -> dict:
    """Gemini's {brand, model, sure} for one RGB crop."""
    body = {"model": MODEL, "store": False, "generation_config": {"thinking_level": THINKING},
            "response_format": {"type": "text", "mime_type": "application/json", "schema": SCHEMA},
            "input": [{"type": "text", "text": QUESTION},
                      {"type": "image", "mime_type": "image/jpeg", "data": base64.b64encode(picture(crop)).decode()}]}
    for n in range(TRIES):
        try:
            r = post(body)
            break
        except OSError as e:  # HTTPError, URLError and timeouts are all OSErrors
            code = getattr(e, "code", None)
            if n == TRIES - 1 or code not in (None, 408, 429, 500, 502, 503, 504):
                why = e.read().decode(errors="replace")[:300] if code else ""
                raise RuntimeError(f"Gemini didn't answer: {e} {why}") from e
            time.sleep(5 * 2**n)
    try:
        if r["status"] != "completed":
            raise ValueError(r["status"])
        text = "".join(c["text"] for s in r["steps"] if s["type"] == "model_output"
                       for c in s["content"] if c["type"] == "text")
        a = json.loads(text)
        return {"brand": str(a["brand"]).strip(), "model": str(a["model"]).strip(), "sure": int(a["sure"])}
    except (KeyError, TypeError, ValueError) as e:
        raise RuntimeError(f"Gemini's answer can't be read: {e!r}") from e


class GeminiMatcher:
    """Stands where match/crops.py's CropMatcher does in the pipeline."""

    def __init__(self, answers: Path):
        if not os.environ.get("GEMINI_API_KEY"):
            raise RuntimeError("set GEMINI_API_KEY first")
        self.file = Path(answers)
        self.setup = json.dumps([MODEL, THINKING, SIDE, QUESTION, SCHEMA])
        self.sha256 = hashlib.sha256(f"{self.setup}{MIN_SURE}".encode()).hexdigest()
        rows = map(json.loads, self.file.read_text().splitlines()) if self.file.exists() else ()
        self.known = {r["crop"]: r for r in rows}
        self.new = 0
        self.lock = threading.Lock()  # streams run in threads

    def ask(self, crop: np.ndarray) -> dict:
        key = hashlib.sha256(f"{self.setup}{crop.shape}".encode() + crop.tobytes()).hexdigest()
        with self.lock:
            if key in self.known:
                return self.known[key]
            if self.new >= MAX_NEW:
                raise RuntimeError(f"stopped after paying for {MAX_NEW} new pictures; the answers are kept in "
                                   f"{self.file}, so run it again to carry on")
            self.new += 1
        a = identify(crop)
        row = {"crop": key, **a, "sku": sku_of(a["brand"], a["model"])}
        with self.lock:
            self.known[key] = row
            with self.file.open("a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    def name(self, cls: str, crop: np.ndarray) -> str | None:
        """The product in an RGB crop, or None when Gemini isn't sure enough. It isn't told the detector's class."""
        row = self.ask(crop)
        return row["sku"] if row["sure"] >= MIN_SURE else None
