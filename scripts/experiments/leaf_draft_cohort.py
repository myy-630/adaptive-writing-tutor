"""Freeze an outcome-blind dev cohort of LEAF first drafts for the live tutor."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/raw/v038-first-pass/leaf.jsonl"
SOURCE_HASH = "6873856178eccd5abb9032b007212a3cf106b28f077fcb418f0c89457900ddfc"
REVISION = "685ad279d0b42d6c1e2b1b70ac8aae5a6d8fb60f"
SEED = 20261201
PARAGRAPH = re.compile(r"(?:[ \t]*(?:\\n|\r?\n)[ \t]*)+")
FORUM_HEADER = re.compile(
    r"^\s*(?:[-*#>\s]*(?:essay|my essay|my answer|writing|topic|prompt|question|task|answer)"
    r"\s*[:\n]|here is my (?:writing|essay)|dear (?:sir|madam)|hello everyone|hi everyone)"
    r"|(?:^|\n)\s*(?:topic|prompt|question|my answer|task 2|word count|source)\s*:"
    r"|(?:^|\n)\s*\*?-{5,}\*?\s*(?:$|\n)|^\s*\[(?:cam|IELTS)"
    r"|(?:^|\n)\s*(?:writing task \d|agree or disagree task|answer)\s*(?:$|\n)"
    r"|\bgive reasons for your answer and include any relevant examples?\b"
    r"|^\s*(?:discuss (?:both|the (?:two|following)) views|to what extent do you)"
    r"|please (?:review|evaluate|correct|rate) my (?:essay|writing)",
    re.I,
)
PERSONAL_MARKERS = re.compile(
    r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b|https?://|www\.|(?<!\w)@[a-z]\w+"
    r"|\b(?:\+\d{1,3}[ -]?)?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}\b"
    r"|\b\d{9,}\b|\b(?:my (?:full )?name is|my address is|my phone number|"
    r"personal statement|statement of purpose|application letter|chevening)\b",
    re.I,
)


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def source_key(url: str) -> str:
    parts = urlsplit(url)
    return f"{parts.netloc.lower()}{parts.path.rstrip('/').casefold()}"


def select_cohort(count: int = 20, seed: int = SEED, *, source: Path = SOURCE) -> list[dict]:
    """Return the same first N eligible records for a fixed source hash and seed."""
    if count < 1:
        raise ValueError("count must be positive")
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE_HASH:
        raise ValueError("LEAF source checksum mismatch")
    seen_texts: set[str] = set()
    seen_urls: set[str] = set()
    candidates = []
    for line, raw in enumerate(data.splitlines(), 1):
        row = json.loads(raw)
        source_text = row["essay_text"]
        url = row["source_url"] or ""
        if not source_text or not url:
            continue
        # LEAF serializes paragraph divisions as literal backslash-n markers.
        # The tutor recognizes blank-line paragraph breaks.
        text = PARAGRAPH.sub("\n\n", source_text).strip()
        fingerprint = digest(" ".join(text.casefold().split()))
        if row["split"] == "train":
            seen_texts.add(fingerprint)
            seen_urls.add(source_key(url))
        elif row["split"] == "dev":
            title = row["essay_title"] or ""
            if (
                not title.strip()
                or not 20 <= len(text.split()) <= 1200
                or FORUM_HEADER.search(text)
                or PERSONAL_MARKERS.search(title + "\n" + text)
            ):
                continue
            record = {
                "line": line,
                "title": title,
                "text": text,
                "word_count": len(text.split()),
                "source_url": url,
                "source_sha256": digest(source_text),
                "draft_sha256": digest(text),
                "split": "dev",
            }
            candidates.append((digest(f"{seed}:{line}"), fingerprint, record))
    selected = []
    for _, fingerprint, record in sorted(candidates):
        url_key = source_key(record["source_url"])
        if fingerprint in seen_texts or url_key in seen_urls:
            continue
        seen_texts.add(fingerprint)
        seen_urls.add(url_key)
        selected.append(record)
        if len(selected) == count:
            return selected
    raise ValueError(f"Only {len(selected)} eligible dev sources available; requested {count}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    cohort = select_cohort(args.count, args.seed)
    print(
        json.dumps(
            {
                "revision": REVISION,
                "file_sha256": SOURCE_HASH,
                "seed": args.seed,
                "title_source": "LEAF essay_title (forum title; no separate task prompt)",
                "records": [{k: v for k, v in row.items() if k != "text"} for row in cohort],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
