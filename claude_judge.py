"""Claude looks at the scan and names the defect. It never changes the numeric score."""
import base64
import hashlib
import io
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from afm_trust import picture, score
from simulate import scan, surface

MODEL = "claude-opus-5-5"
# US$ per million tokens (input, output), checked 16 Dec 2026
PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0)}
LABELS = ("clean", "noise", "line_jumps", "scars", "interference", "slow_feedback")
PROMPT = """You are an expert in atomic force microscopy. The image shows one scan of a nominally flat,
silicon-like surface: trace, retrace and their difference, on one colour scale. Every scan line had its mean and
slope removed for display. Real surface detail appears in both passes.

Line jumps were removed from the display, so judge them from this measurement only:
height jump between neighbouring lines = {jump:.2f} times the roughness of the image.

Name the single main problem:
- clean: the passes agree and no defect dominates
- noise: random grain that differs between the passes
- line_jumps: neighbouring lines sit at different heights
- scars: isolated bright or dark streaks along single lines
- interference: a regular ripple along the scan lines
- slow_feedback: detail smeared along the scan direction, in opposite senses in the two passes

Say what you see, not what you expect. Use low confidence when two answers are plausible."""


class Diagnosis(BaseModel):
    main_problem: Literal["clean", "noise", "line_jumps", "scars", "interference", "slow_feedback"]
    confidence: Literal["low", "medium", "high"]
    evidence: str = Field(description="One or two sentences on what is visible in the image")
    next_action: str = Field(description="One concrete change the operator should try on the next scan")
    usable_for_roughness: bool = Field(description="Could a roughness value from this scan be trusted?")


def by_rules(r):
    """The same question answered with fixed thresholds on the measurements, to see what Claude adds."""
    if r["line_jitter"] > 0.4 * r["raw_rms"]:
        return "line_jumps"
    if r["scar_fraction"] > 0.015:
        return "scars"
    if r["periodic_share"] > 0.1:
        return "interference"
    if r["isotropy"] < 0.5:
        return "slow_feedback"
    return "noise" if r["agreement"] < 0.8 else "clean"


class Judge:
    def __init__(self, api_key=None, model=MODEL, cache="claude_cache.json", client=None):
        if client is None:
            import anthropic
            client = anthropic.Anthropic(api_key=api_key or os.environ["ANTHROPIC_API_KEY"], max_retries=6)
        self.client, self.model, self.path = client, model, Path(cache)
        self.cache = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.tokens, self.lock = [0, 0], threading.Lock()

    @property
    def cost(self):
        """US$ spent by this object."""
        return sum(t * p for t, p in zip(self.tokens, PRICES[self.model])) / 1e6

    def save(self):
        with self.lock:
            old = json.loads(self.path.read_text()) if self.path.exists() else {}
            self.path.write_text(json.dumps(old | self.cache, indent=1))

    def ask(self, r, text, schema, read=0):
        """Show Claude one scan and get an answer in the given form. Answers are cached."""
        key = hashlib.sha256(f"{self.model}|{read}|{text}".encode() + r["images"][0].tobytes()
                             + r["images"][1].tobytes()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        buf = io.BytesIO()
        picture(r).savefig(buf, format="png")
        msg = self.client.messages.parse(
            model=self.model, max_tokens=16000, output_format=schema,
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                             "data": base64.b64encode(buf.getvalue()).decode()}},
                {"type": "text", "text": text}]}])
        with self.lock:
            self.tokens[0] += msg.usage.input_tokens
            self.tokens[1] += msg.usage.output_tokens
        if msg.parsed_output is None:
            raise RuntimeError(f"Claude gave no usable answer (stop reason: {msg.stop_reason})")
        with self.lock:
            self.cache[key] = msg.parsed_output.model_dump()
        return self.cache[key]

    def look(self, r, read=0):
        """Diagnose one result of afm_trust.score. Claude is not told the score or the flags."""
        return self.ask(r, PROMPT.format(jump=r["line_jitter"] / (r["raw_rms"] + 1e-12)), Diagnosis, read)

    def look_many(self, results, read=0, workers=6):
        """Diagnose several scans. A failed call is reported in its own row and does not stop the others."""
        def one(r):
            try:
                return self.look(r, read)
            except Exception as e:
                return {"main_problem": "error", "confidence": "", "evidence": f"{type(e).__name__}: {e}"[:300],
                        "next_action": "", "usable_for_roughness": None}
        with ThreadPoolExecutor(workers) as ex:
            out = list(ex.map(one, results))
        self.save()
        return out


def blind_set(per_label=20, n=256, seed=500):
    """Simulated scans with one known defect each, for an honest test of Claude."""
    import numpy as np
    rng = np.random.default_rng(seed)
    out = []
    for label in LABELS:
        for _ in range(per_label):
            z = surface(n, corr_px=rng.uniform(8, 30), rng=rng)
            s = z.std()
            kw = {"noise": 0.08 * s}
            kw |= {"clean": {}, "noise": {"noise": s * rng.uniform(0.6, 2)},
                   "line_jumps": {"line_jumps": s * rng.uniform(0.8, 3)}, "scars": {"scars": int(rng.integers(12, 50))},
                   "interference": {"interference": s * rng.uniform(0.6, 2)},
                   "slow_feedback": {"slow_feedback": rng.uniform(10, 30)}}[label]
            out.append((label, score(*scan(z, **kw, rng=rng))))
    order = rng.permutation(len(out))
    return [out[i] for i in order]
