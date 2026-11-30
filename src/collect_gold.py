#!/usr/bin/env python3
"""Collect a small, reproducible sample of SciELO Brazil articles and build gold labels.

Source of truth: the official JATS XML served by SciELO's ArticleMeta API
(``format=xmlrsps``). Only CC-BY articles are kept, using the per-article license
element in that XML. Raw XML stays local (data/raw, git-ignored); the repository
only publishes identifiers, DOIs and the extracted metadata (gold_*.jsonl).

Standard library only, so it runs unchanged on a laptop or in Colab.

Example:
    python3 src/collect_gold.py --n 12 --from-date 2025-06-01 --seed 7
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

BASE = "https://articlemeta.scielo.org/api/v1/article/"
XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"
XLINK_HREF = "{http://www.w3.org/1999/xlink}href"
UA = "torchtpu-sprint-scielo-metadata/0.1 (research; polite, small sample)"


def http_get(url: str, retries: int = 3, timeout: int = 40) -> bytes:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (urllib.error.URLError, TimeoutError) as exc:  # network blips only
            last = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"GET failed after {retries} tries: {url}: {last}")


def list_total(collection: str, from_date: str) -> int:
    q = urllib.parse.urlencode({"collection": collection, "from": from_date, "limit": 1})
    meta = json.loads(http_get(f"{BASE}identifiers/?{q}"))["meta"]
    return int(meta["total"])


def identifier_at(collection: str, from_date: str, offset: int) -> dict:
    q = urllib.parse.urlencode(
        {"collection": collection, "from": from_date, "limit": 1, "offset": offset}
    )
    objs = json.loads(http_get(f"{BASE}identifiers/?{q}"))["objects"]
    return objs[0]


def fetch_xml(pid: str, collection: str) -> bytes:
    q = urllib.parse.urlencode({"code": pid, "collection": collection, "format": "xmlrsps"})
    return http_get(f"{BASE}?{q}")


def text_of(el: ET.Element | None) -> str:
    if el is None:
        return ""
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip()


def parse_article(xml_bytes: bytes) -> dict:
    root = ET.fromstring(xml_bytes)
    front = root.find("front")
    jmeta = front.find("journal-meta")
    ameta = front.find("article-meta")

    def lang_of(el: ET.Element, default: str) -> str:
        return el.get(XML_LANG) or default

    doc_lang = root.get(XML_LANG, "")

    titles = {}
    tg = ameta.find("title-group")
    if tg is not None:
        t = tg.find("article-title")
        if t is not None:
            titles[doc_lang or "main"] = text_of(t)
        for tt in tg.findall("trans-title-group"):
            titles[lang_of(tt, "trans")] = text_of(tt.find("trans-title"))

    affs = {}
    for aff in ameta.findall(".//aff"):
        inst = None
        for i in aff.findall("institution"):
            if i.get("content-type") == "original":
                inst = i
        if inst is None:
            inst = aff.find("institution")
        country = aff.find("country")
        affs[aff.get("id", "")] = {
            "text": text_of(aff),
            "institution": text_of(inst),
            "country": text_of(country),
        }

    authors = []
    for c in ameta.findall(".//contrib"):
        if c.get("contrib-type") not in (None, "author"):
            continue
        name = c.find("name")
        if name is None:
            continue
        orcid = ""
        for cid in c.findall("contrib-id"):
            if cid.get("contrib-id-type") == "orcid":
                orcid = text_of(cid)
        rids = [x.get("rid") for x in c.findall("xref") if x.get("ref-type") == "aff"]
        authors.append(
            {
                "surname": text_of(name.find("surname")),
                "given_names": text_of(name.find("given-names")),
                "orcid": orcid,
                "aff_ids": rids,
            }
        )

    abstracts = {}
    for ab in ameta.findall("abstract"):
        abstracts[lang_of(ab, doc_lang or "main")] = text_of(ab)
    for ab in ameta.findall("trans-abstract"):
        abstracts[lang_of(ab, "trans")] = text_of(ab)

    keywords = {}
    for kg in ameta.findall("kwd-group"):
        keywords[lang_of(kg, doc_lang or "main")] = [text_of(k) for k in kg.findall("kwd")]

    funding = {"sources": [], "award_ids": [], "statement": "", "ack": ""}
    for ag in ameta.findall(".//award-group"):
        for fs in ag.findall("funding-source"):
            funding["sources"].append(text_of(fs))
        for ai in ag.findall("award-id"):
            funding["award_ids"].append(text_of(ai))
    fstate = ameta.find(".//funding-statement")
    if fstate is not None:
        funding["statement"] = text_of(fstate)
    ack = root.find(".//ack")
    if ack is not None:
        funding["ack"] = text_of(ack)

    license_url = ""
    for lic in ameta.findall(".//license"):
        href = lic.get(XLINK_HREF) or lic.get("href") or ""
        if href:
            license_url = href
    if not license_url:
        for el in ameta.iter():
            if el.tag.endswith("license_ref"):
                license_url = text_of(el)

    doi = ""
    for aid in ameta.findall("article-id"):
        if aid.get("pub-id-type") == "doi":
            doi = text_of(aid)

    year = ""
    for pd in ameta.findall("pub-date"):
        y = pd.find("year")
        if y is not None:
            year = text_of(y)
            break

    return {
        "doi": doi,
        "journal": text_of(jmeta.find(".//journal-title")),
        "year": year,
        "language": doc_lang,
        "license_url": license_url,
        "title": titles,
        "authors": authors,
        "affiliations": affs,
        "abstract": abstracts,
        "keywords": keywords,
        "funding": funding,
        "has_body": root.find("body") is not None,
        "n_refs": len(root.findall(".//ref")),
    }


def is_cc_by(url: str) -> bool:
    return bool(re.search(r"creativecommons\.org/licenses/by/\d", url or ""))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12, help="how many articles to sample")
    ap.add_argument("--from-date", default="2025-06-01")
    ap.add_argument("--collection", default="scl")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--delay", type=float, default=1.5, help="seconds between requests")
    ap.add_argument("--out", default="data")
    ap.add_argument("--min-year", type=int, default=2025, help="skip articles published before this year")
    ap.add_argument("--lang", default="", help="keep only this main language (pt, en, es); empty = all")
    ap.add_argument("--max-tries", type=int, default=0, help="stop after this many candidates (0 = 3*n)")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    total = list_total(args.collection, args.from_date)
    print(f"candidates since {args.from_date}: {total}")
    max_tries = args.max_tries or 3 * args.n
    offsets = rng.sample(range(total), min(max_tries, total))

    kept, skipped = [], []
    for off in offsets:
        if len(kept) >= args.n:
            break
        time.sleep(args.delay)
        ident = identifier_at(args.collection, args.from_date, off)
        pid = ident["code"]
        time.sleep(args.delay)
        try:
            xml_bytes = fetch_xml(pid, args.collection)
            rec = parse_article(xml_bytes)
        except (RuntimeError, ET.ParseError) as exc:
            skipped.append({"pid": pid, "reason": f"error: {exc}"})
            continue
        if rec["year"].isdigit() and int(rec["year"]) < args.min_year:
            skipped.append({"pid": pid, "reason": f"year={rec['year']}"})
            continue
        if args.lang and rec["language"] != args.lang:
            skipped.append({"pid": pid, "reason": f"lang={rec['language']}"})
            continue
        if not is_cc_by(rec["license_url"]):
            skipped.append({"pid": pid, "reason": f"license={rec['license_url'] or 'none'}"})
            continue
        (out / "raw" / f"{pid}.xml").write_bytes(xml_bytes)
        rec.update({"pid": pid, "collection": args.collection, "offset": off})
        kept.append(rec)
        print(f"  kept {pid}  {rec['year']}  {rec['language']}  {rec['journal'][:40]}")

    with (out / "gold_sample.jsonl").open("w", encoding="utf-8") as fh:
        for rec in kept:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    (out / "skipped.json").write_text(json.dumps(skipped, ensure_ascii=False, indent=1))

    n = len(kept)
    print(f"\nkept {n}, skipped {len(skipped)}")
    if n:
        def pct(k: int) -> str:
            return f"{k}/{n}"
        print("field presence:")
        print("  title        ", pct(sum(1 for r in kept if r["title"])))
        print("  authors      ", pct(sum(1 for r in kept if r["authors"])))
        print("  affiliations ", pct(sum(1 for r in kept if r["affiliations"])))
        print("  abstract     ", pct(sum(1 for r in kept if r["abstract"])))
        print("  keywords     ", pct(sum(1 for r in kept if r["keywords"])))
        print("  funding src  ", pct(sum(1 for r in kept if r["funding"]["sources"])))
        print("  funding stmt ", pct(sum(1 for r in kept if r["funding"]["statement"])))
        print("  ack          ", pct(sum(1 for r in kept if r["funding"]["ack"])))
        print("  has <body>   ", pct(sum(1 for r in kept if r["has_body"])))
        langs = {}
        for r in kept:
            langs[r["language"]] = langs.get(r["language"], 0) + 1
        print("  languages    ", langs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
