#!/usr/bin/env python3
"""Build gold labels and page inputs on a machine SciELO's PDF endpoint answers, then zip them for Colab.

In our Colab runs the ArticleMeta API answered but every PDF download from scielo.br failed
(40 of 40), so the PDFs are fetched locally and only the derived first-page text and PNG are uploaded.
Usage: python3 src/build_colab_inputs.py --pids pids.txt --out data/colab_inputs
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import collect_gold as C  # noqa: E402
import prepare_inputs as P  # noqa: E402


def main() -> int:
    import pymupdf

    ap = argparse.ArgumentParser()
    ap.add_argument("--pids", required=True, help="file with one PID per line")
    ap.add_argument("--out", default="data/colab_inputs")
    ap.add_argument("--delay", type=float, default=1.5)
    ap.add_argument("--dpi", type=int, default=130)
    args = ap.parse_args()

    out = Path(args.out)
    pages = out / "pages"
    pages.mkdir(parents=True, exist_ok=True)
    pids = [p.strip() for p in open(args.pids) if p.strip()]
    gold, failed = [], []
    for pid in pids:
        time.sleep(args.delay)
        try:
            rec = C.parse_article(C.fetch_xml(pid, "scl"))
        except Exception as exc:
            failed.append((pid, f"xml: {exc}"))
            continue
        time.sleep(args.delay)
        data = P.fetch_pdf(pid)
        if data is None:
            failed.append((pid, "pdf"))
            continue
        page = pymupdf.open(stream=data, filetype="pdf")[0]
        (pages / f"{pid}.txt").write_text(page.get_text()[:6000], encoding="utf-8")
        page.get_pixmap(dpi=args.dpi).save(pages / f"{pid}.png")
        rec.update({"pid": pid, "collection": "scl", "offset": None})
        gold.append(rec)
        print("ok", pid, flush=True)
    gpath = out / "gold_sample.jsonl"
    gpath.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in gold), encoding="utf-8")
    zpath = out.with_suffix(".zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(gpath, "gold_sample.jsonl")
        for f in sorted(pages.iterdir()):
            z.write(f, f"pages/{f.name}")
    print(f"ready {len(gold)}/{len(pids)}  failed {failed}  -> {zpath} ({zpath.stat().st_size/1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
