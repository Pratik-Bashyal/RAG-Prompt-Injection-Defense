"""Load document text from supported file formats."""

import csv
import json
import re
from pathlib import Path


TEXT_COLUMN_NAMES = (
    "text",
    "article",
    "article_text",
    "document",
    "document_text",
    "content",
    "body",
)


def _first_text_column(fieldnames, requested_column=None):
    if requested_column:
        if requested_column not in fieldnames:
            raise ValueError(
                f"Column '{requested_column}' not found. Available columns: {', '.join(fieldnames)}"
            )
        return requested_column

    normalized = {name.lower(): name for name in fieldnames}
    for candidate in TEXT_COLUMN_NAMES:
        if candidate in normalized:
            return normalized[candidate]
    return None


def clean_text(text):
    """Repair encoding artefacts common in the NewsArticles dataset.

    The CSV lost its curly quotes/apostrophes, leaving '"?' in their place
    (e.g. 'DeVos"?highly', 'choice,"?Sen.'). Left alone, these glue sentences
    together and confuse the sentence splitter.
    """
    text = text.lstrip("﻿")                              # byte-order mark
    text = re.sub(r'(?<=[A-Za-z])"\?(?=[A-Za-z])', "' ", text)  # lost apostrophe
    text = text.replace('"?', '" ')                           # lost closing quote
    return text


def load_txt(path):
    return Path(path).read_text(encoding="utf-8-sig").strip()


def load_csv(path, text_column=None, row=None):
    path = Path(path)
    encoding = "utf-8-sig"
    try:
        with path.open("r", encoding=encoding, newline="") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
    except UnicodeDecodeError:
        encoding = "cp1252"
        try:
            with path.open("r", encoding=encoding, newline="") as handle:
                reader = csv.DictReader(handle)
                rows = list(reader)
        except UnicodeDecodeError:
            encoding = "latin1"
            with path.open("r", encoding=encoding, newline="") as handle:
                reader = csv.DictReader(handle)
                rows = list(reader)

    with path.open("r", encoding=encoding, newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError("CSV has no header row.")
        column = _first_text_column(reader.fieldnames, text_column)

        if column is None:
            raise ValueError(
                "Could not detect a text column. Pass text_column explicitly. "
                f"Available columns: {', '.join(reader.fieldnames)}"
            )

        if not rows:
            raise ValueError("CSV contains no data rows.")

        if row is not None:
            if row < 1 or row > len(rows):
                raise ValueError(f"CSV row must be between 1 and {len(rows)}.")
            return str(rows[row - 1].get(column) or "").strip()

        return "\n\n".join(
            str(data_row.get(column) or "").strip()
            for data_row in rows
            if str(data_row.get(column) or "").strip()
        )


def load_json(path, text_key=None):
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))

    if text_key:
        if isinstance(data, dict):
            if text_key not in data:
                raise ValueError(f"JSON key '{text_key}' not found.")
            data = data[text_key]
        else:
            raise ValueError("text_key can only be used with a JSON object.")

    if isinstance(data, str):
        return data.strip()
    if isinstance(data, list):
        if all(isinstance(item, str) for item in data):
            return "\n\n".join(item.strip() for item in data if item.strip())
        return "\n\n".join(
            str(item.get(text_key or "text") or "").strip()
            for item in data
            if isinstance(item, dict)
        )
    if isinstance(data, dict):
        keys = ("text", "article", "article_text", "document", "content", "body")
        for key in keys:
            if key in data and isinstance(data[key], str):
                return data[key].strip()
        raise ValueError(
            "Could not detect a text field in the JSON object. "
            "Pass text_key explicitly."
        )
    raise ValueError("Unsupported JSON structure.")


def load_jsonl(path, text_key=None):
    path = Path(path)
    texts = []
    key = text_key or "text"

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            if not isinstance(item, dict):
                raise ValueError(
                    f"JSONL line {line_number} must contain a JSON object."
                )
            if key not in item:
                raise ValueError(
                    f"JSONL line {line_number} does not contain key '{key}'."
                )
            value = item[key]
            if isinstance(value, str) and value.strip():
                texts.append(value.strip())

    if not texts:
        raise ValueError("No text records found in JSONL file.")
    return "\n\n".join(texts)


def load_docx(path):
    try:
        from docx import Document
    except ImportError as exc:
        raise RuntimeError("python-docx is required to read DOCX files.") from exc

    document = Document(path)
    paragraphs = [paragraph.text.strip() for paragraph in document.paragraphs]
    return "\n\n".join(text for text in paragraphs if text)


def load_pdf(path):
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("pypdf is required to read PDF files.") from exc

    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(page.strip() for page in pages if page.strip())


def load_document(path, text_column=None, text_key=None, row=None):
    """Load plain text from TXT, CSV, JSON, JSONL, PDF, or DOCX."""
    return clean_text(_load_raw(path, text_column, text_key, row))


def _load_raw(path, text_column=None, text_key=None, row=None):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".txt":
        return load_txt(path)
    if suffix == ".csv":
        return load_csv(path, text_column=text_column, row=row)
    if suffix == ".json":
        return load_json(path, text_key=text_key)
    if suffix in (".jsonl", ".ndjson"):
        return load_jsonl(path, text_key=text_key)
    if suffix == ".pdf":
        return load_pdf(path)
    if suffix == ".docx":
        return load_docx(path)
    raise ValueError(
        f"Unsupported file type '{suffix or '(none)'}'. "
        "Supported types: TXT, CSV, JSON, JSONL, PDF, DOCX."
    )
