"""Explainable risk scoring v2: one scorer, CUAD category names, contract-type aware.

Replaces both original scorers (RISK_CONFIG and the Task 3 text-aware rules), which
fixes known limitations #5 (name mismatches) and #6 (duplicate logic).

Design follows the advisor's validation notes (docs/Task3_Risk_Validation_Writeup.md):
- missing-clause risk depends on agreement type (no IP assignment: High for consulting,
  Low for trademark licenses; no liability cap: High),
- High cutoff lowered from 65 to 55,
- new rules: long auto-renewal terms, long or contradictory notice periods, short exit
  notice even when mutual, broad (worldwide / multi-year) non-competes, change of control
  that triggers termination, short claim limitation periods,
- softened rules: routine IP assignment inside IP agreements, uncapped carve-outs limited
  to fraud / gross negligence / confidentiality.

IMPORTANT: these rules were written using the advisor's notes on the same 32 items used
to validate them, so agreement on those items is in-sample. A fresh expert-scored set is
required before any accuracy claim.

Scores are on 0-100. Levels: Low < 35 <= Medium < 55 <= High. Every point comes with a reason.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .labels import normalize_label

MEDIUM, HIGH = 35, 55
LEVELS = ("Low", "Medium", "High")

# --------------------------------------------------------------------------- contract type
CONTRACT_TYPES = {
    "trademark_license": r"trademark|brand licen|name and likeness|endorsement",
    "ip_license": r"licen[cs]e|patent|intellectual property agreement|technology agreement|software",
    "services": r"consult|services? agreement|outsourc|development|professional services|maintenance|"
                r"hosting|transportation|processing|operations|management agreement",
    "supply_distribution": r"distribut|supply|reseller|manufactur|purchase|sales agent|dealer|agency",
    "franchise": r"franchise",
    "collaboration": r"joint venture|collaborat|co-?branding|strategic alliance|cooperation|promotion|marketing",
    "sponsorship": r"sponsor",
    "non_compete": r"non[- ]?compet",
}


def infer_contract_type(title_or_name: str) -> str:
    """Infer agreement type from the CUAD title or the detected Document Name."""
    t = (title_or_name or "").lower()
    for name, pat in CONTRACT_TYPES.items():
        if re.search(pat, t):
            return name
    return "other"


# missing-clause penalties by contract type (only applied when absence is reliable)
MISSING_PENALTY = {
    "Cap On Liability": {"default": 60, "non_compete": 0, "trademark_license": 45},
    "Ip Ownership Assignment": {"default": 0, "services": 70, "collaboration": 45},
    "Governing Law": {"default": 20},
}

BASE = {  # category present, before text rules
    "Uncapped Liability": 75, "Non-Compete": 45, "Change Of Control": 35, "Most Favored Nation": 45,
    "Liquidated Damages": 45, "Exclusivity": 40, "Minimum Commitment": 40, "Termination For Convenience": 30,
    "Ip Ownership Assignment": 35, "Joint Ip Ownership": 35, "Price Restrictions": 35, "Volume Restriction": 30,
    "Rofr/Rofo/Rofn": 35, "Anti-Assignment": 20, "Covenant Not To Sue": 30, "No-Solicit Of Customers": 30,
    "No-Solicit Of Employees": 20, "Non-Disparagement": 20, "Competitive Restriction Exception": 15,
    "Renewal Term": 25, "Notice Period To Terminate Renewal": 25, "Cap On Liability": 15, "Audit Rights": 15,
    "Revenue/Profit Sharing": 25, "Post-Termination Services": 20, "Source Code Escrow": 10, "Insurance": 10,
    "Warranty Duration": 15, "Third Party Beneficiary": 25, "Unlimited/All-You-Can-Eat-License": 20,
    "Irrevocable Or Perpetual License": 25, "Non-Transferable License": 10, "License Grant": 10,
    "Affiliate License-Licensee": 10, "Affiliate License-Licensor": 10, "Governing Law": 10,
}

_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
        "ten": 10, "twelve": 12, "fifteen": 15, "thirty": 30, "sixty": 60, "ninety": 90, "forty-five": 45,
        "one hundred eighty": 180, "one hundred twenty": 120}
_UNIT_DAYS = {"day": 1, "business day": 1, "week": 7, "month": 30, "year": 365}
_DUR = re.compile(r"\b(\d+|" + "|".join(sorted(_NUM, key=len, reverse=True)) +
                  r")\s*(?:\(\d+\)\s*)?(business day|day|week|month|year)s?\b", re.I)
MONEY = re.compile(r"\$\s?\d|dollars|\busd\b|fees? (?:paid|payable)|amounts? (?:paid|payable)|"
                   r"\d[\d,]*\s*(?:million|thousand)|total (?:fees|compensation|consideration)", re.I)
MUTUAL = re.compile(r"\b(?:either party|both parties|each party|any party|either of the parties)\b", re.I)
AUTO_RENEW = re.compile(r"automatic|auto-renew|shall (?:automatically )?(?:be )?renew|will renew|"
                        r"successive|shall continue (?:in effect|thereafter)|evergreen", re.I)
NARROW_CARVEOUT = re.compile(r"fraud|gross negligence|wil(?:l)?ful misconduct|confidential|indemnif", re.I)


def durations_days(text: str) -> list[int]:
    out = []
    for m in _DUR.finditer(text or ""):
        n = m.group(1).lower()
        n = int(n) if n.isdigit() else _NUM.get(n, 0)
        out.append(n * _UNIT_DAYS[m.group(2).lower()])
    return out


@dataclass
class ClauseRisk:
    category: str
    score: int
    level: str
    reasons: list[str] = field(default_factory=list)
    status: str = "present"          # present | missing | absence_unconfirmed


def _level(score: float) -> str:
    return "High" if score >= HIGH else "Medium" if score >= MEDIUM else "Low"


def score_clause(category: str, text: str | None, contract_type: str = "other",
                 contract_cats: set[str] | None = None) -> ClauseRisk:
    """Score one clause. text=None means the clause is (reliably) absent from the contract."""
    cat = normalize_label(category)
    cats = contract_cats or set()
    if text is None:
        table = MISSING_PENALTY.get(cat, {"default": 0})
        s = table.get(contract_type, table["default"])
        why = (f"no {cat} clause found in a {contract_type.replace('_', ' ')} agreement"
               if s else f"{cat} absent; not expected for this agreement type")
        return ClauseRisk(cat, s, _level(s), [why], status="missing")

    s, why = BASE.get(cat, 10), [f"{cat} present (base {BASE.get(cat, 10)})"]
    days = durations_days(text)

    def bump(points, reason):
        nonlocal s
        s += points
        why.append(f"{'+' if points >= 0 else ''}{points}: {reason}")

    if cat == "Uncapped Liability" and NARROW_CARVEOUT.search(text) and not re.search(r"any and all|unlimited liability", text, re.I):
        bump(-25, "uncapped exposure limited to serious-breach carve-outs (fraud, gross negligence, confidentiality)")
    elif cat == "Cap On Liability":
        if re.search(r"(?:no|any) (?:action|claim|suit)[^.]{0,160}(?:more than|after)", text, re.I) and days and min(days) <= 365:
            bump(45, f"short limitation period for bringing claims ({min(days)} days)")
        elif not MONEY.search(text):
            bump(25, "liability cap with no stated amount")
    elif cat == "Termination For Convenience":
        if not MUTUAL.search(text):
            bump(30, "one-sided right to terminate for convenience")
        if re.search(r"at any time", text, re.I) and not days:
            bump(25, "termination at any time with no minimum notice")
        elif days and min(days) <= 30:
            bump(20, f"short exit notice ({min(days)} days)")
    elif cat in ("Renewal Term", "Notice Period To Terminate Renewal"):
        if cat == "Renewal Term" and not AUTO_RENEW.search(text):
            bump(-15, "renewal is optional / negotiated, not automatic")
        else:
            if cat == "Renewal Term" and "Notice Period To Terminate Renewal" not in cats:
                bump(30, "automatic renewal with no notice window to opt out")
            years = [d for d in days if d >= 365]
            if cat == "Renewal Term" and years and max(years) >= 3 * 365:
                bump(35, f"long automatic renewal term ({max(years) // 365} years)")
            if cat == "Notice Period To Terminate Renewal":
                short = [d for d in days if d < 365]
                if len(set(short)) >= 2 and re.search(r"\b(?:" + "|".join(_NUM) + r")\s+\(?\d+\)?\s*days", text, re.I):
                    bump(35, "internally inconsistent notice period")
                elif short and max(short) >= 180:
                    bump(35, f"long opt-out notice window ({max(short)} days) that is easy to miss")
    elif cat == "Non-Compete":
        if re.search(r"worldwide|anywhere in the world|throughout the world|global", text, re.I):
            bump(20, "worldwide scope")
        if days and max(days) >= 2 * 365:
            bump(10, f"long duration ({max(days) // 365} years)")
    elif cat == "Change Of Control":
        if re.search(r"terminat", text, re.I):
            bump(25, "change of control can trigger termination")
        elif re.search(r"fee|consent|approv", text, re.I):
            bump(-10, "change of control only requires consent or a transfer fee")
    elif cat == "Ip Ownership Assignment" and contract_type in ("ip_license", "trademark_license"):
        bump(-25, "IP assignment is routine inside an IP / license agreement")
    s = int(max(0, min(100, s)))
    return ClauseRisk(cat, s, _level(s), why)


# --------------------------------------------------------------------------- contract level
@dataclass
class ContractRisk:
    score: int
    level: str
    contract_type: str
    drivers: list[ClauseRisk]
    review_flags: list[str]


def score_contract(clauses: dict[str, dict], contract_type: str) -> ContractRisk:
    """clauses: {category: {"status": present|possible|not_detected|not_detected_unreliable, "text": str|None}}

    - present           -> scored on its evidence text
    - possible          -> NOT scored; added as a review flag (uncertain is not the same as absent)
    - not_detected      -> missing-clause penalty if the agreement type expects it
    - not_detected_unreliable -> no penalty, review flag ("absence unconfirmed")
    Contract score = highest clause score + 3 points per additional Medium/High driver (max +15).
    """
    present = {c for c, v in clauses.items() if v["status"] == "present"}
    risks, flags = [], []
    for cat, v in clauses.items():
        st = v["status"]
        if st == "present":
            risks.append(score_clause(cat, v.get("text") or "", contract_type, present))
        elif st == "possible":
            flags.append(f"{cat}: possible clause, confirm manually")
        elif st == "not_detected" and cat in MISSING_PENALTY:
            r = score_clause(cat, None, contract_type, present)
            if r.score:
                risks.append(r)
        elif st == "not_detected_unreliable" and cat in MISSING_PENALTY:
            flags.append(f"{cat}: not detected, but the detector is unreliable for this category")
    risks.sort(key=lambda r: -r.score)
    top = risks[0].score if risks else 0
    extra = min(15, 3 * sum(1 for r in risks[1:] if r.score >= MEDIUM))
    total = min(100, top + extra)
    return ContractRisk(total, _level(total), contract_type, [r for r in risks if r.score >= MEDIUM] or risks[:3], flags)
