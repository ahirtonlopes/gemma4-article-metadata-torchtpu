"""Extraction harness: send first-page text or image to a vLLM server and score the JSON.

Standard library only. Gold labels come from SciELO's JATS XML (data/gold_sample.jsonl).
Funding has no automatic gold (absent from the XML): it is scored only on the articles
listed in an optional hand-annotated file (pid -> list of funding agencies).
Measures: field accuracy, valid-JSON rate, throughput, TTFT, latency, cost per 1,000 articles.
"""
from __future__ import annotations

import base64
import difflib
import json
import re
import statistics
import time
import unicodedata
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "language": {"type": "string", "enum": ["pt", "en", "es"]},
        "authors": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"surname": {"type": "string"}, "given_names": {"type": "string"}},
                "required": ["surname", "given_names"],
            },
        },
        "affiliations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"institution": {"type": "string"}, "country": {"type": "string"}},
                "required": ["institution", "country"],
            },
        },
        "abstract": {"type": "string"},
        "keywords": {"type": "array", "items": {"type": "string"}},
        "funding": {"type": "array", "items": {"type": "string"}},
        "doi": {"type": "string"},
    },
    "required": ["title", "language", "authors", "affiliations", "abstract", "keywords", "funding", "doi"],
}

# The instruction and schema come first and are identical for every request, so prefix
# caching has a long shared prefix; the article content comes last.
INSTRUCTION = (
    "You extract bibliographic metadata from the first page of a scientific article. "
    "Return only one JSON object with the keys title, language (pt, en or es: the main "
    "language of the article), authors (surname and given_names, one entry per author, "
    "in order), affiliations (institution name as printed and country, one entry per distinct "
    "affiliation), abstract (in the main language of the article, as printed, not translated), "
    "keywords (in the main language, one string each), funding (names of funding agencies, "
    "empty list if none is stated) and doi (empty string if absent). "
    "Copy the text exactly as printed. Do not invent anything."
)


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(c for c in s if not unicodedata.combining(c)).casefold()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def load_gold(path: str) -> dict:
    return {r["pid"]: r for r in map(json.loads, open(path, encoding="utf-8"))}


def build_messages(pid: str, mode: str, pages: str, constrained: bool) -> list:
    sys_msg = INSTRUCTION
    if not constrained:  # without constrained decoding the schema must be in the prompt
        sys_msg += " JSON schema: " + json.dumps(SCHEMA)
    p = Path(pages)
    if mode == "text":
        user = [{"type": "text", "text": (p / f"{pid}.txt").read_text(encoding="utf-8")}]
    else:
        b64 = base64.b64encode((p / f"{pid}.png").read_bytes()).decode()
        user = [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": "Extract the metadata from this page."},
        ]
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user}]


def _post_stream(base: str, body: dict) -> dict:
    """POST a streaming chat request; return text, TTFT, latency and token counts."""
    body = dict(body, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(
        f"{base}/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    text, ttft, chunks, usage = [], None, 0, {}
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                evt = json.loads(payload)
                if evt.get("usage"):
                    usage = evt["usage"]
                for ch in evt.get("choices", []):
                    piece = (ch.get("delta") or {}).get("content")
                    if piece:
                        if ttft is None:
                            ttft = time.time() - t0
                        chunks += 1
                        text.append(piece)
    except Exception as exc:
        return {"error": str(exc)[:300], "latency": time.time() - t0}
    return {
        "text": "".join(text), "ttft": ttft if ttft is not None else time.time() - t0,
        "latency": time.time() - t0,
        "completion_tokens": usage.get("completion_tokens", chunks),
        "prompt_tokens": usage.get("prompt_tokens", 0),
    }


def call(base: str, model: str, messages: list, constrained: bool, max_tokens: int = 2000) -> dict:
    body = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens}
    if constrained:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "metadata", "schema": SCHEMA},
        }
    return _post_stream(base, body)


def parse_json(text: str):
    t = text.strip()
    t = re.sub(r"^```(?:json)?|```$", "", t, flags=re.M).strip()
    try:
        obj = json.loads(t)
        return obj if isinstance(obj, dict) else None
    except Exception:
        m = re.search(r"\{.*\}", t, flags=re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
                return obj if isinstance(obj, dict) else None
            except Exception:
                return None
    return None


def f1(pred: set, gold: set) -> float:
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    tp = len(pred & gold)
    if tp == 0:
        return 0.0
    p, r = tp / len(pred), tp / len(gold)
    return 2 * p * r / (p + r)


def fuzzy_f1(pred: list, gold: list, thr: float = 0.8) -> float:
    """F1 where two strings match if their similarity ratio is >= thr (affiliation, funding)."""
    pred, gold = [norm(x) for x in pred if norm(x)], [norm(x) for x in gold if norm(x)]
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0

    def match(a, b):
        return a in b or b in a or difflib.SequenceMatcher(None, a, b).ratio() >= thr

    rec = sum(any(match(g, p) for p in pred) for g in gold) / len(gold)
    prec = sum(any(match(p, g) for g in gold) for p in pred) / len(pred)
    return 0.0 if rec + prec == 0 else 2 * rec * prec / (rec + prec)


def score(obj: dict, gold: dict, funding_gold: list | None = None) -> dict:
    """Per-field scores. A field the XML does not have is None (not scored), never a zero."""
    gold_titles = [norm(t) for t in gold["title"].values()]
    gold_abs = [norm(a) for a in gold["abstract"].values() if a]
    t = norm(str(obj.get("title", "")))
    a = norm(str(obj.get("abstract", "")))[:600]
    g_auth = {norm(x["surname"]) for x in gold["authors"]}
    p_auth = {norm(str(x.get("surname", ""))) for x in obj.get("authors", []) if isinstance(x, dict)}
    p_kw = {norm(str(k)) for k in obj.get("keywords", [])}
    g_kw = [{norm(k) for k in ks} for ks in gold["keywords"].values() if ks]
    g_aff = [v.get("institution") or v.get("text", "") for v in gold["affiliations"].values()]
    p_aff = [str(x.get("institution", "")) for x in obj.get("affiliations", []) if isinstance(x, dict)]
    p_fund = [str(x) for x in obj.get("funding", [])] if isinstance(obj.get("funding"), list) else []
    return {
        "title_exact": float(t in gold_titles),
        "title_sim": max((difflib.SequenceMatcher(None, t, g).ratio() for g in gold_titles), default=0.0),
        "authors_f1": f1(p_auth, g_auth) if g_auth else None,
        "affiliations_f1": fuzzy_f1(p_aff, g_aff) if g_aff else None,
        "keywords_f1": max(f1(p_kw, g) for g in g_kw) if g_kw else None,
        "abstract_sim": (max(difflib.SequenceMatcher(None, a, g[:600]).ratio() for g in gold_abs)
                         if gold_abs else None),
        "doi_exact": float(norm(str(obj.get("doi", ""))) == norm(gold["doi"])) if gold["doi"] else None,
        "language_ok": float(obj.get("language") == gold["language"]) if gold["language"] else None,
        "funding_f1": fuzzy_f1(p_fund, funding_gold) if funding_gold is not None else None,
    }


def _pct(values: list, q: float):
    if not values:
        return None
    v = sorted(values)
    return round(v[min(len(v) - 1, int(q * len(v)))], 2)


def run(base: str, model: str, gold: dict, pages: str, mode: str, constrained: bool,
        concurrency: int = 8, pids: list | None = None, funding_gold: dict | None = None,
        chip_hour_usd: float = 2.70, chips: int = 1) -> dict:
    pids = pids or sorted(gold)
    funding_gold = funding_gold or {}
    msgs = {pid: build_messages(pid, mode, pages, constrained) for pid in pids}
    t0 = time.time()
    with ThreadPoolExecutor(concurrency) as ex:
        res = list(ex.map(lambda pid: call(base, model, msgs[pid], constrained), pids))
    wall = time.time() - t0
    errors = [r for r in res if "error" in r]
    ok = [(pid, r) for pid, r in zip(pids, res) if "error" not in r]
    parsed = [(pid, parse_json(r["text"])) for pid, r in ok]
    valid = [(pid, o) for pid, o in parsed if o is not None]
    scores = [score(o, gold[pid], funding_gold.get(pid)) for pid, o in valid]
    mean, counts = {}, {}
    for k in (scores[0] if scores else {}):
        vals = [s[k] for s in scores if s[k] is not None]
        if vals:
            mean[k], counts[k] = round(statistics.mean(vals), 3), len(vals)
    lat = [r["latency"] for _, r in ok]
    ttft = [r["ttft"] for _, r in ok]
    toks = sum(r["completion_tokens"] for _, r in ok)
    return {
        "mode": mode, "constrained": constrained, "n": len(pids), "concurrency": concurrency,
        "http_errors": len(errors), "valid_json_rate": round(len(valid) / len(pids), 3),
        "wall_s": round(wall, 1), "articles_per_s": round(len(pids) / wall, 3),
        "out_tok_per_s": round(toks / wall, 1),
        "prompt_tokens_mean": round(statistics.mean(r["prompt_tokens"] for _, r in ok), 0) if ok else 0,
        "ttft_p50_s": _pct(ttft, 0.5), "ttft_p95_s": _pct(ttft, 0.95),
        "lat_p50_s": _pct(lat, 0.5), "lat_p95_s": _pct(lat, 0.95),
        # on-demand list price of the chip-hours the run kept busy; Colab itself is not billed per chip
        "cost_per_1k_usd": round(wall / len(pids) * 1000 / 3600 * chip_hour_usd * chips, 2),
        "scores": mean, "n_scored": counts, "first_error": errors[0]["error"] if errors else "",
    }


# ---- which structured-output features work on this server ------------------------------
def _chat_schema(base: str, model: str, prompt: str, schema: dict) -> tuple[str, str]:
    body = {"model": model, "temperature": 0, "max_tokens": 300,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "probe", "schema": schema}}}
    r = _post_stream(base, body)
    return r.get("text", ""), r.get("error", "")


def probe_features(base: str, model: str) -> list[dict]:
    """Send one small request per JSON-schema feature and check the reply actually obeys it."""
    p = "Maria Silva, 31 years old, lives in Recife, speaks Portuguese and English. Return her data."
    cases = {
        "flat_object": ({"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
                         "required": ["name", "age"]}, lambda o: isinstance(o["name"], str) and isinstance(o["age"], int)),
        "nested_object": ({"type": "object", "properties": {"person": {"type": "object", "properties": {
            "name": {"type": "string"}}, "required": ["name"]}}, "required": ["person"]},
            lambda o: isinstance(o["person"]["name"], str)),
        "array_of_strings": ({"type": "object", "properties": {"languages": {"type": "array", "items": {"type": "string"}}},
                              "required": ["languages"]}, lambda o: isinstance(o["languages"], list) and o["languages"]),
        "array_of_objects": ({"type": "object", "properties": {"items": {"type": "array", "items": {
            "type": "object", "properties": {"k": {"type": "string"}, "v": {"type": "string"}},
            "required": ["k", "v"]}}}, "required": ["items"]},
            lambda o: all(set(i) == {"k", "v"} for i in o["items"])),
        "enum": ({"type": "object", "properties": {"city": {"type": "string", "enum": ["Recife", "Natal", "Salvador"]}},
                  "required": ["city"]}, lambda o: o["city"] in ("Recife", "Natal", "Salvador")),
        "integer_range": ({"type": "object", "properties": {"age": {"type": "integer", "minimum": 0, "maximum": 120}},
                           "required": ["age"]}, lambda o: 0 <= o["age"] <= 120),
        "string_pattern": ({"type": "object", "properties": {"zip": {"type": "string", "pattern": "^[0-9]{5}-[0-9]{3}$"}},
                            "required": ["zip"]}, lambda o: bool(re.match(r"^[0-9]{5}-[0-9]{3}$", o["zip"]))),
        "nullable_anyof": ({"type": "object", "properties": {"phone": {"anyOf": [{"type": "string"}, {"type": "null"}]}},
                            "required": ["phone"]}, lambda o: o["phone"] is None or isinstance(o["phone"], str)),
        "additional_properties_false": ({"type": "object", "properties": {"name": {"type": "string"}},
                                         "required": ["name"], "additionalProperties": False},
                                        lambda o: set(o) == {"name"}),
    }
    out = []
    for name, (schema, check) in cases.items():
        text, err = _chat_schema(base, model, p, schema)
        obj = parse_json(text)
        try:
            ok = bool(obj is not None and check(obj))
        except Exception:
            ok = False
        out.append({"feature": name, "ok": ok, "error": err[:120], "reply": text[:120].replace("\n", " ")})
    return out
