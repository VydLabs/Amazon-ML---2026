
"""Deterministic normalization for business entity records.

The functions in this module use only the supplied data. They intentionally keep
the original text out of the blocking contract and expose reusable fields for
Person B's feature engineering code.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, Iterable, Tuple


_LEGAL_SUFFIXES = {
    "inc": "incorporated",
    "incorporated": "incorporated",
    "corp": "corporation",
    "corporation": "corporation",
    "co": "company",
    "company": "company",
    "ltd": "limited",
    "limited": "limited",
    "llc": "llc",
    "pvt": "private",
    "private": "private",
    "plc": "plc",
    "llp": "llp",
}

_ADDRESS_ABBREVIATIONS = {
    "rd": "road",
    "rds": "roads",
    "st": "street",
    "str": "street",
    "ave": "avenue",
    "av": "avenue",
    "blvd": "boulevard",
    "dr": "drive",
    "ln": "lane",
    "hwy": "highway",
    "pkwy": "parkway",
    "ct": "court",
    "pl": "place",
    "apt": "apartment",
    "no": "number",
}


def _base_text(value: Any) -> str:
    """Normalize Unicode, whitespace, and punctuation without dropping scripts."""
    text = "" if value is None else str(value)
    text = unicodedata.normalize("NFKC", text).casefold()
    text = text.replace("&", " and ")
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def _replace_tokens(text: str, replacements: Dict[str, str]) -> str:
    return " ".join(replacements.get(token, token) for token in text.split())


def normalize_name(value: Any) -> Tuple[str, Tuple[str, ...]]:
    """Return normalized name text and a sorted, duplicate-free token tuple."""
    clean = _replace_tokens(_base_text(value), _LEGAL_SUFFIXES)
    tokens = tuple(sorted(set(clean.split())))
    return clean, tokens


def normalize_address(value: Any) -> Tuple[str, Tuple[str, ...]]:
    """Return normalized address text and tokens with common abbreviations expanded."""
    clean = _replace_tokens(_base_text(value), _ADDRESS_ABBREVIATIONS)
    tokens = tuple(sorted(set(clean.split())))
    return clean, tokens


def _first_numeric_token(tokens: Iterable[str]) -> str:
    for token in tokens:
        if token.isdigit() and len(token) >= 4:
            return token
    return ""


def normalize_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """Map a raw TSV row to the shared normalized-record contract."""
    name_clean, name_tokens = normalize_name(record.get("business_name", ""))
    addr_clean, addr_tokens = normalize_address(record.get("business_address", ""))
    country_clean = _base_text(record.get("country", ""))
    return {
        "entity_id": str(record.get("entity_id", "")),
        "name_clean": name_clean,
        "name_tokens": name_tokens,
        "addr_clean": addr_clean,
        "addr_tokens": addr_tokens,
        "city": "",
        "state": "",
        "country": country_clean,
        "name_first": name_tokens[0] if name_tokens else "",
        "address_number": _first_numeric_token(addr_tokens),
    }


def normalize_records(records: Iterable[Dict[str, Any]]) -> list[Dict[str, Any]]:
    """Normalize an iterable of raw rows while preserving input order."""
    return [normalize_record(record) for record in records]