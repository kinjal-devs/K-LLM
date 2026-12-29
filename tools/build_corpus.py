"""Build a clean, attribution-preserving corpus from Common Pile's OER Commons subset.

Run: python -m tools.build_corpus --target-words 200000
Uses only the Python standard library. The source archive is cached under data/cache/.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import urllib.request
from pathlib import Path
from typing import Iterable

DATASET_URL = (
    "https://huggingface.co/datasets/common-pile/oercommons_filtered/"
    "resolve/main/oercommons-0000.json.gz?download=true"
)
ALLOWED_LICENSES = {"public domain", "cc by", "cc by-sa"}
USER_AGENT = "K-LLM-corpus-builder/1.0 (educational research)"


def normalize_license(value: object) -> str:
    return re.sub(r"\\s+", " ", str(value or "").strip().lower())


def clean_text(value: object) -> str:
    text = str(value or "").replace("\x00", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[\\t ]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(line for line in lines if line)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def words(text: str) -> list[str]:
    return text.split()


def download_dataset(destination: Path, timeout: int = 60) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(DATASET_URL, headers={"User-Agent": USER_AGENT})
    temporary = destination.with_suffix(destination.suffix + ".part")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response, temporary.open("wb") as out:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def iter_records(archive: Path) -> Iterable[dict]:
    with gzip.open(archive, "rt", encoding="utf-8", errors="replace") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict):
                yield record


def build_corpus(
    archive: Path,
    output: Path,
    manifest: Path,
    target_words: int = 200_000,
    min_document_words: int = 40,
    max_document_words: int = 20_000,
) -> dict:
    if target_words <= 0 or min_document_words <= 0 or max_document_words < min_document_words:
        raise ValueError("Word limits must be positive and max_document_words >= min_document_words")

    output.parent.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    selected: list[str] = []
    provenance: list[dict] = []
    total_words = 0
    stats = {"records_seen": 0, "license_rejected": 0, "empty_or_short": 0, "duplicates": 0, "selected": 0}

    for record in iter_records(archive):
        stats["records_seen"] += 1
        metadata = record.get("metadata") or {}
        if not isinstance(metadata, dict):
            stats["license_rejected"] += 1
            continue
        license_name = str(metadata.get("license") or "").strip()
        if normalize_license(license_name) not in ALLOWED_LICENSES:
            stats["license_rejected"] += 1
            continue

        text = clean_text(record.get("text"))
        tokens = words(text)
        if len(tokens) < min_document_words:
            stats["empty_or_short"] += 1
            continue
        if len(tokens) > max_document_words:
            tokens = tokens[:max_document_words]
            text = " ".join(tokens)

        fingerprint = re.sub(r"\\W+", " ", text.lower()).strip()
        if not fingerprint or fingerprint in seen:
            stats["duplicates"] += 1
            continue
        seen.add(fingerprint)

        remaining = target_words - total_words
        if remaining <= 0:
            break
        if len(tokens) > remaining:
            tokens = tokens[:remaining]
            text = " ".join(tokens)

        if len(tokens) < min_document_words:
            break

        title = str(metadata.get("title") or "Untitled").strip()
        author = str(metadata.get("author") or "").strip()
        url = str(metadata.get("url") or record.get("id") or "").strip()
        selected.append(text)
        provenance.append({
            "title": title,
            "author": author,
            "license": license_name,
            "source_url": url,
            "source": str(record.get("source") or "oercommons"),
            "words_included": len(tokens),
            "truncated_to_target": len(tokens) < len(words(clean_text(record.get("text")))),
        })
        total_words += len(tokens)
        stats["selected"] += 1
        if total_words >= target_words:
            break

    if not selected:
        raise ValueError("No eligible documents found. Check the archive and its licence metadata.")

    # Write atomically so an interrupted run cannot leave a partial final corpus.
    temporary_output = output.with_suffix(output.suffix + ".part")
    temporary_manifest = manifest.with_suffix(manifest.suffix + ".part")
    try:
        temporary_output.write_text("\n\n".join(selected) + "\n", encoding="utf-8")
        temporary_manifest.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in provenance),
            encoding="utf-8",
        )
        temporary_output.replace(output)
        temporary_manifest.replace(manifest)
    finally:
        temporary_output.unlink(missing_ok=True)
        temporary_manifest.unlink(missing_ok=True)

    return {
        **stats,
        "words": total_words,
        "characters": sum(len(text) for text in selected),
        "output": str(output),
        "manifest": str(manifest),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build K-LLM's v2 corpus from openly licensed OER Commons records.")
    parser.add_argument("--archive", type=Path, default=Path("data/cache/oercommons-0000.json.gz"))
    parser.add_argument("--output", type=Path, default=Path("data/learning_corpus_v2.txt"))
    parser.add_argument("--manifest", type=Path, default=Path("data/learning_corpus_v2.sources.jsonl"))
    parser.add_argument("--target-words", type=int, default=200_000)
    parser.add_argument("--min-document-words", type=int, default=40)
    parser.add_argument("--max-document-words", type=int, default=20_000)
    parser.add_argument("--timeout", type=int, default=60)
    args = parser.parse_args()

    try:
        if not args.archive.exists():
            print(f"Downloading dataset to {args.archive} ...")
            download_dataset(args.archive, timeout=args.timeout)
        result = build_corpus(
            args.archive, args.output, args.manifest, args.target_words,
            args.min_document_words, args.max_document_words,
        )
    except Exception as exc:
        print(f"Corpus build failed: {exc}", file=sys.stderr)
        return 1

    print("CORPUS BUILD: PASS")
    for key, value in result.items():
        print(f"{key}: {value}")
    print("Licence filter: Public Domain, CC BY, CC BY-SA (metadata labels)")
    print("Review source licences and attribution before redistribution.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
