import gzip
import json

from tools.build_corpus import build_corpus, clean_text, normalize_license


def _write_archive(path, records):
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")


def _record(text, license_name="Public Domain", title="Lesson"):
    return {
        "text": text,
        "source": "oercommons",
        "metadata": {
            "license": license_name,
            "title": title,
            "author": "Example Author",
            "url": "https://example.org/lesson",
        },
    }


def test_license_normalization_and_text_cleaning():
    assert normalize_license(" CC   BY-SA ") == "cc by-sa"
    assert clean_text(" alpha  \r\n\r\n beta\t gamma ") == "alpha\n\nbeta gamma"


def test_build_corpus_filters_licences_deduplicates_and_tracks_sources(tmp_path):
    archive = tmp_path / "sample.json.gz"
    output = tmp_path / "corpus.txt"
    manifest = tmp_path / "sources.jsonl"
    sample = " ".join(["educational"] * 50)
    _write_archive(archive, [
        _record(sample, "Public Domain", "First"),
        _record(sample, "CC BY 4.0", "Duplicate"),
        _record(" ".join(["notallowed"] * 60), "CC BY-NC", "Non-commercial"),
        _record("tiny text", "Public Domain", "Too short"),
        _record(" ".join(["science"] * 60), "CC BY-SA 4.0", "Second"),
    ])

    result = build_corpus(archive, output, manifest, target_words=80, min_document_words=10)

    assert result["words"] == 80
    assert result["selected"] == 2
    assert result["duplicates"] == 1
    assert result["license_rejected"] == 1
    assert len(output.read_text(encoding="utf-8").split()) == 80
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    assert [row["title"] for row in rows] == ["First", "Second"]
    assert rows[0]["license"] == "Public Domain"


def test_build_corpus_rejects_empty_eligible_set(tmp_path):
    archive = tmp_path / "sample.json.gz"
    _write_archive(archive, [_record(" ".join(["words"] * 50), "CC BY-NC")])
    try:
        build_corpus(archive, tmp_path / "out.txt", tmp_path / "manifest.jsonl", min_document_words=10)
    except ValueError as exc:
        assert "No eligible documents" in str(exc)
    else:
        raise AssertionError("Expected no eligible documents to fail")
