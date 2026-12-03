"""
drug_sources.py — build the drug knowledge file from public, official sources.

Two sources, each a public API with no key:
  • NLM RxClass (MED-RT)  rxnav.nlm.nih.gov/REST/rxclass
      which drugs may treat or prevent a condition (may_treat, may_prevent), each drug's physiologic effects
      (has_pe), mechanism of action (has_moa) and contraindicated conditions (ci_with).
  • openFDA drug label    api.fda.gov/drug/label.json
      the current FDA prescription label (SPL, as on DailyMed) of the single-ingredient
      product, kept as verbatim sections. Found by ingredient name, or by the ingredient's
      UNII from RxNorm when the label spells the name differently.

A drug is listed for an indication only when both agree: MED-RT says it may treat or may
prevent one of the indication's conditions (a MeSH class: RxClass lists the drugs of its narrower
conditions too, so an ear-drop antiseptic for otitis externa is a Bacterial Infections drug), AND its FDA label's Indications and Usage names one of the
indication's terms (for a medical gas, whose label has no such section, the use statement
on its container label). Nothing in the output is hand-written about a drug: our own tables
(medrt_vocabulary.py) only translate MED-RT and label words into the engine's variables.

Responses are cached on disk (one file per request), so a rebuild is reproducible and
can resume after openFDA's daily limit (1,000 requests a day without a key).

  python -m oslian_demo.medication.engine.drug_sources --cache CACHE_DIR --out FILE
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..case_targets import INDICATIONS
from .fda_label import base_name, indication_text, parse_label_record
from .medrt_vocabulary import label_measured_effects, mapped_effects

RXNORM = "https://rxnav.nlm.nih.gov/REST"
RXCLASS = f"{RXNORM}/rxclass"
LABEL_URL = "https://api.fda.gov/drug/label.json"
RX = "HUMAN PRESCRIPTION DRUG"


class Fetcher:
    """GET JSON with an on-disk cache. A 404 is an empty answer, cached like any other."""

    def __init__(self, cache: Path, pause_s: float = 0.3):
        self.cache, self.pause_s = cache, pause_s
        cache.mkdir(parents=True, exist_ok=True)
        self.requests = 0

    def get(self, url: str) -> Dict[str, Any]:
        path = self.cache / (hashlib.sha256(url.encode()).hexdigest()[:24] + ".json")
        if path.exists():
            return json.loads(path.read_text())
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "oslian-demo-knowledge-build"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = json.loads(r.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    data = {}
                    break
                if e.code in (429, 500, 502, 503) and attempt < 3:
                    time.sleep(5 * 2 ** attempt)
                    continue
                raise
            except (urllib.error.URLError, TimeoutError):
                if attempt < 3:
                    time.sleep(5 * 2 ** attempt)
                    continue
                raise
        self.requests += 1
        time.sleep(self.pause_s)
        path.write_text(json.dumps({"url": url, "data": data}))
        return {"url": url, "data": data}


def _q(base: str, **params) -> str:
    return f"{base}?{urllib.parse.urlencode(params)}"


# ── MED-RT ────────────────────────────────────────────────────────────────────
def medrt_condition(f: Fetcher, name: str) -> Optional[str]:
    """The MeSH class id of a MED-RT condition, by its exact name."""
    data = f.get(_q(f"{RXCLASS}/class/byName.json", className=name, classTypes="DISEASE"))["data"]
    for c in (data.get("rxclassMinConceptList") or {}).get("rxclassMinConcept", []):
        if c["className"].lower() == name.lower():
            return c["classId"]
    return None


# MED-RT relations that make a drug a candidate: treatment, and prevention (antiplatelets
# are filed as "may prevent myocardial infarction", not "may treat" it).
RELATIONS = ("may_treat", "may_prevent")


def medrt_members(f: Fetcher, class_id: str, rela: str) -> List[Tuple[str, str]]:
    """(ingredient name, RxCUI) of every ingredient MED-RT relates to this condition by `rela`."""
    data = f.get(_q(f"{RXCLASS}/classMembers.json", classId=class_id, relaSource="MEDRT",
                    rela=rela, ttys="IN"))["data"]
    members = (data.get("drugMemberGroup") or {}).get("drugMember", [])
    return sorted({(m["minConcept"]["name"], m["minConcept"]["rxcui"]) for m in members})


def medrt_drug(f: Fetcher, rxcui: str) -> Dict[str, List[str]]:
    """Every MED-RT relation of one ingredient: rela -> sorted class names."""
    data = f.get(_q(f"{RXCLASS}/class/byRxcui.json", rxcui=rxcui, relaSource="MEDRT"))["data"]
    out: Dict[str, set] = {}
    for x in (data.get("rxclassDrugInfoList") or {}).get("rxclassDrugInfo", []):
        out.setdefault(x["rela"], set()).add(x["rxclassMinConceptItem"]["className"])
    return {k: sorted(v) for k, v in sorted(out.items())}


# ── openFDA label ─────────────────────────────────────────────────────────────
def ingredient_unii(f: Fetcher, rxcui: str) -> Optional[str]:
    """The FDA substance code (UNII) RxNorm records for an ingredient."""
    data = f.get(_q(f"{RXNORM}/rxcui/{rxcui}/property.json", propName="UNII_CODE"))["data"]
    props = (data.get("propConceptGroup") or {}).get("propConcept", [])
    return props[0]["propValue"] if props else None


def _search(f: Fetcher, field: str, value: str) -> List[Dict[str, Any]]:
    search = f'openfda.{field}:"{value}" AND openfda.product_type:"{RX}"'
    return f.get(_q(LABEL_URL, search=search, limit=50))["data"].get("results", [])


def label_candidates(f: Fetcher, ingredient: str, rxcui: str) -> List[Dict[str, Any]]:
    """Current prescription labels whose only active substance is this ingredient.

    Found by name, which also finds its salts (metoprolol -> metoprolol succinate). When no
    label carries the name as RxNorm spells it ("insulin, regular, human" is "INSULIN
    HUMAN" on the label), by the ingredient's UNII instead."""
    want = base_name(ingredient)
    out = [r for r in _search(f, "substance_name", ingredient)
           if len(subs := r.get("openfda", {}).get("substance_name", [])) == 1
           and base_name(subs[0]).startswith(want)]
    if out:
        return out
    unii = ingredient_unii(f, rxcui)
    if not unii:
        return []
    return [r for r in _search(f, "unii", unii) if r.get("openfda", {}).get("unii") == [unii]]


def _mentions(text: str, terms: List[str]) -> List[str]:
    low = text.lower()
    return [t for t in terms if re.search(r"\b" + re.escape(t.lower()), low)]


def pick_label(records: List[Dict[str, Any]], terms: List[str]) -> Optional[Dict[str, Any]]:
    """The label that names the most indication terms, then the one with a dosage section,
    then the newest. None when no label names any term."""
    def ind(r):
        return " ".join(r.get("indications_and_usage") or r.get("package_label_principal_display_panel") or [])
    named = [r for r in records if _mentions(ind(r), terms)]
    if not named:
        return None
    return max(named, key=lambda r: (len(_mentions(ind(r), terms)), bool(r.get("dosage_and_administration")),
                                     r.get("effective_time") or ""))


# ── assembly ──────────────────────────────────────────────────────────────────
def build(f: Fetcher, log=print) -> Dict[str, Any]:
    # 1. MED-RT: which ingredients may treat or prevent each indication's conditions
    pool: Dict[str, Dict[str, Any]] = {}
    for key, spec in INDICATIONS.items():
        for cond in spec["medrt_conditions"]:
            cid = medrt_condition(f, cond)
            if not cid:
                raise ValueError(f"MED-RT has no condition named {cond!r} ({key})")
            for rela in RELATIONS:
                for name, rxcui in medrt_members(f, cid, rela):
                    d = pool.setdefault(name, {"rxcui": rxcui, "medrt_for": {}})
                    d["medrt_for"].setdefault(key, []).append({"relation": rela, "condition": cond})
    log(f"MED-RT: {len(pool)} ingredients may treat or prevent at least one indication")

    # 2. openFDA: keep a drug for an indication only when its label names that indication
    drugs: Dict[str, Dict[str, Any]] = {}
    no_label = []
    for i, (name, d) in enumerate(sorted(pool.items()), 1):
        records = label_candidates(f, name, d["rxcui"])
        if not records:
            no_label.append(name)
            continue
        terms = sorted({t for k in d["medrt_for"] for t in INDICATIONS[k]["label_terms"]})
        rec = pick_label(records, terms)
        if rec is None:
            continue
        entry = parse_label_record(rec, name)
        ind_text = indication_text(entry["label_sections"])
        agreed = {k: conds for k, conds in d["medrt_for"].items()
                  if _mentions(ind_text, INDICATIONS[k]["label_terms"])}
        if not agreed:
            continue
        medrt = medrt_drug(f, d["rxcui"])
        entry["source"]["selection"] = {"labels_considered": len(records),
                                        "indication_terms_named": _mentions(ind_text, terms)}
        entry["measured_effects"] = label_measured_effects(entry["label_sections"])
        drugs[name] = {
            "rxcui": d["rxcui"],
            "indications": {k: {"medrt": sorted(conds, key=lambda c: (c["relation"], c["condition"])),
                                "label_terms": _mentions(ind_text, INDICATIONS[k]["label_terms"])}
                            for k, conds in sorted(agreed.items())},
            "medrt": {r: medrt.get(r, []) for r in ("may_treat", "may_prevent", "has_moa", "has_pe", "ci_with")},
            "effects": mapped_effects(medrt.get("has_pe", [])),
            "label": entry,
        }
        if i % 50 == 0:
            log(f"  {i}/{len(pool)} checked, {len(drugs)} kept, {f.requests} requests so far")
    log(f"kept {len(drugs)} drugs; {len(no_label)} MED-RT ingredients have no single-ingredient "
        f"prescription label on openFDA")
    return {
        "_metadata": {
            "schema_version": "drug-knowledge-1",
            "built": date.today().isoformat(),
            "sources": {
                "NLM RxClass MED-RT": RXCLASS,
                "NLM RxNorm (ingredient UNII)": RXNORM,
                "openFDA drug label (FDA SPL / DailyMed)": LABEL_URL,
            },
            "rule": ("a drug is listed for an indication only when MED-RT says it may treat or prevent one of the "
                     "indication's conditions and its FDA label's Indications and Usage names one of the "
                     "indication's terms"),
            "drug_count": len(drugs),
            "dose_note": "dose rules are label text, extracted_unverified until a human validates them",
        },
        "drugs": drugs,
    }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache", required=True, type=Path, help="directory for cached API responses")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    fetcher = Fetcher(a.cache)
    out = build(fetcher)
    a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {a.out} ({a.out.stat().st_size / 1e6:.1f} MB), {fetcher.requests} new requests")
