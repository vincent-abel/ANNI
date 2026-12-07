#!/usr/bin/env python3
"""Fetch the high-quality mix that run1b reads during its WSD decay.

    ~/.venvs/anni-data/bin/python scripts/fetch_decay.py --data data/docs

The last 15% of run1b (the decay) reads this mix instead of the main one,
as OLMo 2 and Llama 3 do for their final annealing. It is mostly English, the
language HellaSwag tests, plus enough code and French to keep both:

  web   HuggingFaceFW/fineweb-edu full dumps, newest first, documents with an
        educational score (int_score) of 4 or 5 only (ODC-By 1.0)
  code  codeparrot/github-code-clean shards from the first one up, as the main
        mix read them from the last one down; same languages, licenses and
        size limit as fetch_mix.py
  fr    epfml/FineWeb2-HQ fra_Latn, the top 10% of FineWeb-2 French by a
        quality classifier (ODC-By 1.0)

Dropped:
- every document already in the main mix, train or validation (same key as
  scripts/dedup_docs.py), and exact duplicates within this mix;
- English documents from wikihow, one of HellaSwag's two sources, and any
  English document that shares a 13-word sequence with a HellaSwag
  validation context followed by one of its endings (the GPT-3 check).

The keys of the main mix are cached in DATA/decay_seen.bin, so a rerun skips
the 30-minute pass over the main mix. Each downloaded shard is deleted once
read unless --keep-raw is given.

Output (gitignored), in --data:
  decay_web.txt, decay_code.txt, decay_fr.txt   each document followed by DOC_SEP
  decay.SOURCE                                  URLs, licenses, counts, time
"""
from __future__ import annotations

import argparse
import datetime
import json
import re
import sys
import urllib.request
from pathlib import Path

from dedup_docs import TRAIN, VAL, docs, key
from fetch_mix import CODE_LANGS, DOC_SEP, HF, MAX_CODE_BYTES, PERMISSIVE, clean, download, rows

ROOT = Path(__file__).resolve().parents[1]
API = "https://huggingface.co/api/datasets"
WEB_REPO = "HuggingFaceFW/fineweb-edu"
CODE_URL = (HF + "/codeparrot/github-code-clean/resolve/main/data/"
            "train-{:05d}-of-00880.parquet")
CODE_SHARDS_USED = 117	# the main mix read shards 879 down to 763
FR_REPO = "epfml/FineWeb2-HQ"
NGRAM = 13
WORD = re.compile(r"[a-z0-9]+")


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def listing(repo: str, path: str) -> list[str]:
    req = urllib.request.Request(f"{API}/{repo}/tree/main/{path}",
                                 headers={"User-Agent": "anni-fetch/1.0"})
    with urllib.request.urlopen(req) as r:
        return sorted(x["path"] for x in json.load(r))


def seen_keys(data: Path) -> set[bytes]:
    cache = data / "decay_seen.bin"
    if cache.exists():
        raw = cache.read_bytes()
        seen = {raw[i:i + 12] for i in range(0, len(raw), 12)}
        print(f"fetch_decay: {len(seen)} main-mix keys from {cache.name}", flush=True)
        return seen
    seen = set()
    for name in VAL + TRAIN:
        for d in docs(data / name):
            seen.add(key(d))
        print(f"fetch_decay: {len(seen)} keys after {name}", flush=True)
    part = cache.with_suffix(".part")
    with open(part, "wb") as f:
        for k in seen:
            f.write(k)
    part.replace(cache)
    return seen


def words(text: str) -> list[str]:
    return WORD.findall(text.lower())


def hellaswag_ngrams(path: Path) -> set[int]:
    """13-grams of each validation context followed by each of its endings."""
    grams = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        cols = line.split("\t")
        ctx = words(cols[1])
        for ending in cols[2:]:
            w = ctx + words(ending)
            for i in range(len(w) - NGRAM + 1):
                grams.add(hash(" ".join(w[i:i + NGRAM])))
    return grams


def contaminated(text: str, grams: set[int]) -> bool:
    w = words(text)
    return any(hash(" ".join(w[i:i + NGRAM])) in grams for i in range(len(w) - NGRAM + 1))


class Out:
    def __init__(self, path: Path, seen: set[bytes], target_gb: float):
        self.f = open(path, "w", encoding="utf-8")
        self.seen = seen
        self.target = target_gb * 1e9
        self.bytes = self.docs = self.dup = 0

    def full(self) -> bool:
        return self.bytes >= self.target

    def add(self, text: str) -> None:
        text = clean(text)
        if not text:
            return
        b = text.encode("utf-8", "surrogatepass")
        k = key(b)
        if k in self.seen:
            self.dup += 1
            return
        self.seen.add(k)
        self.f.write(text)
        self.f.write(DOC_SEP)
        self.docs += 1
        self.bytes += len(b) + 1

    def close(self) -> None:
        self.f.close()


def shard(url: str, raw: Path, keep: bool):
    """Download a shard, yield its path, then drop it unless kept."""
    dest = raw / url.split("/resolve/main/")[1]
    path = download(url, dest)
    yield path
    if not keep:
        path.unlink(missing_ok=True)


def fetch_web(data: Path, seen: set[bytes], gb: float, keep: bool) -> str:
    grams = hellaswag_ngrams(ROOT / "data/hellaswag_val.tsv")
    print(f"fetch_decay: {len(grams)} HellaSwag 13-grams", flush=True)
    out = Out(data / "decay_web.txt", seen, gb)
    low = wikihow = hs = files = 0
    dumps = [p for p in listing(WEB_REPO, "data") if "CC-MAIN" in p][::-1]
    for dump in dumps:
        for path in listing(WEB_REPO, dump):
            for local in shard(f"{HF}/{WEB_REPO}/resolve/main/{path}", data / "raw", keep):
                for r in rows(local, ["text", "url", "int_score"]):
                    if r["int_score"] < 4:
                        low += 1
                    elif "wikihow." in (r["url"] or ""):
                        wikihow += 1
                    elif contaminated(r["text"], grams):
                        hs += 1
                    else:
                        out.add(r["text"])
                    if out.full():
                        break
            files += 1
            print(f"fetch_decay: web {files} files, {out.docs} docs, {out.bytes / 1e9:.2f} GB, "
                  f"{out.dup} seen, {wikihow} wikihow, {hs} HellaSwag overlaps", flush=True)
            if out.full():
                break
        if out.full():
            break
    out.close()
    return (f"web: {HF}/{WEB_REPO} data/CC-MAIN-* newest first, {files} files, int_score >= 4, "
            f"{out.docs} docs, {out.bytes} bytes; dropped {low} below score 4, {out.dup} "
            f"already seen, {wikihow} wikihow, {hs} sharing a 13-gram with HellaSwag val. "
            f"License: ODC-By 1.0.")


def fetch_code(data: Path, seen: set[bytes], gb: float, keep: bool) -> str:
    out = Out(data / "decay_code.txt", seen, gb)
    langs = set(CODE_LANGS)
    used = 0
    for i in range(880 - CODE_SHARDS_USED):
        for local in shard(CODE_URL.format(i), data / "raw", keep):
            for r in rows(local, ["code", "language", "license", "size"]):
                if (r["language"] in langs and r["license"] in PERMISSIVE
                        and r["size"] <= MAX_CODE_BYTES):
                    out.add(r["code"])
                if out.full():
                    break
        used += 1
        print(f"fetch_decay: code {used} shards, {out.docs} files, {out.bytes / 1e9:.2f} GB, "
              f"{out.dup} seen", flush=True)
        if out.full():
            break
    out.close()
    return (f"code: {CODE_URL} shards 0..{used - 1}, langs {','.join(CODE_LANGS)}, licenses "
            f"{','.join(sorted(PERMISSIVE))}, {out.docs} files, {out.bytes} bytes, "
            f"{out.dup} already seen.")


def fetch_fr(data: Path, seen: set[bytes], gb: float, keep: bool) -> str:
    out = Out(data / "decay_fr.txt", seen, gb)
    files = 0
    for path in listing(FR_REPO, "fra_Latn"):
        for local in shard(f"{HF}/{FR_REPO}/resolve/main/{path}", data / "raw", keep):
            for r in rows(local, ["text"]):
                out.add(r["text"])
                if out.full():
                    break
        files += 1
        print(f"fetch_decay: fr {files} files, {out.docs} docs, {out.bytes / 1e9:.2f} GB, "
              f"{out.dup} seen", flush=True)
        if out.full():
            break
    out.close()
    return (f"fr: {HF}/{FR_REPO} fra_Latn, {files} files, {out.docs} docs, {out.bytes} bytes, "
            f"{out.dup} already seen. License: ODC-By 1.0.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/docs"),
                    help="the main mix's text files; the output goes there too")
    ap.add_argument("--web-gb", type=float, default=10.1, help="English to keep, in GB")
    ap.add_argument("--code-gb", type=float, default=1.0, help="code to keep, in GB")
    ap.add_argument("--fr-gb", type=float, default=0.55, help="French to keep, in GB")
    ap.add_argument("--keep-raw", action="store_true", help="keep the downloaded shards")
    args = ap.parse_args()

    data = Path(args.data)
    seen = seen_keys(data)
    lines = [f"retrieved: {utc_now()}"]
    for gb, fetch in ((args.code_gb, fetch_code), (args.fr_gb, fetch_fr),
                      (args.web_gb, fetch_web)):
        if gb > 0:
            lines.append(fetch(data, seen, gb, args.keep_raw))
    (data / "decay.SOURCE").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
