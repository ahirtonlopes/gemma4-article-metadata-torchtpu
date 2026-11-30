#!/usr/bin/env python3
"""Download the article PDFs listed in data/gold_sample.jsonl and derive model inputs.

For each article: first-page text (PDF text layer) and a first-page PNG. Runs in the
Colab kernel (needs pymupdf; never touches the TPU). PDFs and images are NOT
redistributed (data/pages is git-ignored), only identifiers and metadata are.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

UA = "torchtpu-sprint-scielo-metadata/0.1 (research; polite, small sample)"
URL = "https://www.scielo.br/scielo.php?script=sci_pdf&pid={pid}"


LAST_ERR = ""


def fetch_pdf(pid: str, tries: int = 6) -> bytes | None:
    global LAST_ERR
    for k in range(tries):
        try:
            req = urllib.request.Request(URL.format(pid=pid), headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            if data[:4] == b"%PDF":
                return data
            LAST_ERR = f"not a PDF ({len(data)} bytes, starts {data[:60]!r})"
        except Exception as exc:
            LAST_ERR = f"{type(exc).__name__}: {str(exc)[:160]}"
        time.sleep(4 * (k + 1))
    return None


def main() -> int:
    import pymupdf as fitz

    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="data/gold_sample.jsonl")
    ap.add_argument("--pages", default="data/pages")
    ap.add_argument("--delay", type=float, default=2.0)
    ap.add_argument("--dpi", type=int, default=130)
    ap.add_argument("--max-chars", type=int, default=6000)
    args = ap.parse_args()

    out = Path(args.pages)
    out.mkdir(parents=True, exist_ok=True)
    ok, failed = 0, []
    for line in open(args.gold, encoding="utf-8"):
        pid = json.loads(line)["pid"]
        txt, png = out / f"{pid}.txt", out / f"{pid}.png"
        if txt.exists() and png.exists():
            ok += 1
            continue
        time.sleep(args.delay)
        data = fetch_pdf(pid)
        if data is None:
            failed.append(pid)
            continue
        (out / f"{pid}.pdf").write_bytes(data)
        doc = fitz.open(stream=data, filetype="pdf")
        page = doc[0]
        txt.write_text(page.get_text()[: args.max_chars], encoding="utf-8")
        page.get_pixmap(dpi=args.dpi).save(png)
        ok += 1
    print(f"inputs ready: {ok}, failed: {len(failed)} {failed}")
    if failed:
        print("last failure reason:", LAST_ERR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
