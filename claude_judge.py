"""Claude looks at the scan and names the defect. It never changes the numeric score."""
import base64
import hashlib
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from afm_trust import picture, score
from simulate import scan, surface

MODEL = "claude-sonnet-5-5"
PRICE = (2.0, 10.0)          # US$ per million tokens (input, output), checked 16 Dec 2026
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


class Judge:
    def __init__(self, api_key=None, model=MODEL, cache="claude_cache.json", client=None):
        if client is None:
            import anthropic
            client = anthropic.Anthropic(api_key=api_key or os.environ["ANTHROPIC_API_KEY"], max_retries=4)
        self.client, self.model, self.path = client, model, Path(cache)
        self.cache = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.tokens = [0, 0]

    @property
    def cost(self):
        return sum(t * p for t, p in zip(self.tokens, PRICE)) / 1e6

    def look(self, r):
        """Diagnose one result of afm_trust.score. Claude is not told the score or the flags."""
        buf = io.BytesIO()
        picture(r).savefig(buf, format="png")
        png = buf.getvalue()
        text = PROMPT.format(jump=r["line_jitter"] / (r["raw_rms"] + 1e-12))
        key = hashlib.sha256(self.model.encode() + text.encode() + r["images"][0].tobytes()
                             + r["images"][1].tobytes()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        msg = self.client.messages.parse(
            model=self.model, max_tokens=8000, output_format=Diagnosis,
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                             "data": base64.b64encode(png).decode()}},
                {"type": "text", "text": text}]}])
        self.tokens[0] += msg.usage.input_tokens
        self.tokens[1] += msg.usage.output_tokens
        if msg.parsed_output is None:
            raise RuntimeError(f"Claude gave no usable answer (stop reason: {msg.stop_reason})")
        self.cache[key] = msg.parsed_output.model_dump()
        return self.cache[key]

    def look_many(self, results, workers=4):
        """Diagnose several scans. A failed call is reported in its own row and does not stop the others."""
        def one(r):
            try:
                return self.look(r)
            except Exception as e:
                return {"main_problem": "error", "confidence": "", "evidence": f"{type(e).__name__}: {e}"[:300],
                        "next_action": "", "usable_for_roughness": None}
        with ThreadPoolExecutor(workers) as ex:
            out = list(ex.map(one, results))
        self.path.write_text(json.dumps(self.cache, indent=1))
        return out


def blind_set(per_label=5, n=256, seed=500):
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
