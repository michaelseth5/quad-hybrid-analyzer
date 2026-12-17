"""Canonical CUAD label names and name normalization.

The original project mixed two spellings of category names:
- names derived from CUAD question ids (e.g. "Notice Period To Terminate Renewal")
- names from category_descriptions.csv (e.g. "Notice Period to Terminate Renewal",
  "IP Ownership Assignment").
Risk rules keyed on one spelling silently missed the other (known limitation #5).
Everything in this package uses the question-id spelling below, and every
external name goes through `normalize_label` first.
"""
from __future__ import annotations

import re

# Sorted order matches the team's label_to_id mapping (Yutika's Task 9 notebook).
LABELS: list[str] = [
    "Affiliate License-Licensee",
    "Affiliate License-Licensor",
    "Agreement Date",
    "Anti-Assignment",
    "Audit Rights",
    "Cap On Liability",
    "Change Of Control",
    "Competitive Restriction Exception",
    "Covenant Not To Sue",
    "Document Name",
    "Effective Date",
    "Exclusivity",
    "Expiration Date",
    "Governing Law",
    "Insurance",
    "Ip Ownership Assignment",
    "Irrevocable Or Perpetual License",
    "Joint Ip Ownership",
    "License Grant",
    "Liquidated Damages",
    "Minimum Commitment",
    "Most Favored Nation",
    "No-Solicit Of Customers",
    "No-Solicit Of Employees",
    "Non-Compete",
    "Non-Disparagement",
    "Non-Transferable License",
    "Notice Period To Terminate Renewal",
    "Parties",
    "Post-Termination Services",
    "Price Restrictions",
    "Renewal Term",
    "Revenue/Profit Sharing",
    "Rofr/Rofo/Rofn",
    "Source Code Escrow",
    "Termination For Convenience",
    "Third Party Beneficiary",
    "Uncapped Liability",
    "Unlimited/All-You-Can-Eat-License",
    "Volume Restriction",
    "Warranty Duration",
]
assert len(LABELS) == 41 and LABELS == sorted(LABELS)

LABEL_TO_ID = {name: i for i, name in enumerate(LABELS)}
_KEY = {re.sub(r"[^a-z0-9]", "", name.lower()): name for name in LABELS}


def category_from_qa_id(qa_id: str) -> str:
    """CUAD qa ids look like '<contract title>__<Category>' (sometimes with a _N suffix)."""
    return re.sub(r"_\d+$", "", qa_id.split("__")[-1])


def normalize_label(name: str) -> str:
    """Map any spelling ("Category: IP Ownership Assignment", "ip ownership assignment") to canonical."""
    cleaned = re.sub(r"^category:\s*", "", name.strip(), flags=re.I)
    key = re.sub(r"[^a-z0-9]", "", cleaned.lower())
    if key not in _KEY:
        raise KeyError(f"Unknown CUAD category: {name!r}")
    return _KEY[key]


def is_cuad_label(name: str) -> bool:
    try:
        normalize_label(name)
        return True
    except KeyError:
        return False
