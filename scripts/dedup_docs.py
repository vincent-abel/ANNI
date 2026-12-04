#!/usr/bin/env python3
"""Drop exact duplicate documents from the 555M mix, in place.

    python3 scripts/dedup_docs.py data/docs

Reads the text files written by fetch_mix.py and fetch_code.py, where every
document ends with DOC_SEP. Two documents are the same when their text is
equal after lowercasing and collapsing whitespace.

- A train document that also appears in a validation file is dropped, so the
  held-out loss measures text the model never saw.
- Among train documents, the first copy is kept, in the order of TRAIN below.

Each file is rewritten through a .part file. Counts go to stdout and to
DIR/dedup.SOURCE. Running it twice drops nothing the second time.
"""
from __future__ import annotations

import datetime
import hashlib
import os
import re
import sys
from pathlib import Path

DOC_SEP = b"\x1e"
VAL = ["mix_val_web.txt", "mix_val_code.txt", "fr2_val.txt"]
TRAIN = ["mix_web.txt", "web2.txt", "mix_code.txt", "code2.txt", "fr2.txt"]
CHUNK = 64 << 20
SPACE = re.compile(rb"\s+")


def docs(path: Path):
    """Yield each document of a DOC_SEP-terminated file, without the separator."""
    rest = b""
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            parts = (rest + chunk).split(DOC_SEP)
            rest = parts.pop()
            yield from parts
    if rest:
        yield rest


def key(doc: bytes) -> bytes:
    return hashlib.blake2b(SPACE.sub(b" ", doc.lower()).strip(), digest_size=12).digest()


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    data = Path(sys.argv[1])
    for name in VAL + TRAIN:
        if not (data / name).is_file():
            print(f"dedup_docs: missing {data / name}", file=sys.stderr)
            return 1
    val = set()
    for name in VAL:
        for d in docs(data / name):
            val.add(key(d))
    print(f"dedup_docs: {len(val)} distinct validation documents", flush=True)
    seen = set()
    lines = []
    for name in TRAIN:
        src = data / name
        part = src.with_suffix(src.suffix + ".part")
        kept = in_val = dup = 0
        dropped_bytes = 0
        with open(part, "wb") as out:
            for d in docs(src):
                k = key(d)
                if k in val:
                    in_val += 1
                elif k in seen:
                    dup += 1
                else:
                    seen.add(k)
                    out.write(d)
                    out.write(DOC_SEP)
                    kept += 1
                    continue
                dropped_bytes += len(d) + 1
        os.replace(part, src)
        line = (f"{name}: kept {kept}, dropped {dup} duplicates and {in_val} "
                f"validation copies ({dropped_bytes / 1e6:.1f} MB)")
        print(f"dedup_docs: {line}", flush=True)
        lines.append(line)
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    with open(data / "dedup.SOURCE", "w", encoding="utf-8") as f:
        f.write(f"deduplicated: {now}\n")
        f.write("exact match after lowercasing and collapsing whitespace; "
                "train copies of validation documents dropped.\n")
        for line in lines:
            f.write(line + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
