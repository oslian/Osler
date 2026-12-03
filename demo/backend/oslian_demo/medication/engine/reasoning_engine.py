"""
reasoning_engine.py — indication → candidate drugs → patient safety gate → explainable output.

Drugs come from ``drug_knowledge.json``, built by drug_sources.py from NLM MED-RT and the
FDA labels on openFDA. A drug is a candidate for an indication only when both sources
agreed at build time (MED-RT may_treat or may_prevent, and the label's Indications and Usage names it).
Its mechanism is MED-RT's own text (mechanism of action, physiologic effects); the effects
our vocabulary can place on the body are matched to the indication's treatment targets to
explain the choice, never to invent one.
"""
from __future__ import annotations
import json
from typing import Any, Dict, List, Optional

from ...config import MEDICATION_DATA_DIR
from ...shared.ontology import OSLIAN_STATE_ONTOLOGY
from .patient_profile import PatientProfile
from .drug_safety_gate import evaluate
from .clinical_role import assign_clinical_role
from .body_effects import body_effects


def load_knowledge(name: str) -> Dict[str, Any]:
    """Read one knowledge file from ``medication/data/``."""
    return json.loads((MEDICATION_DATA_DIR / name).read_text(encoding="utf-8"))


def _arrow(direction): return "↓" if direction == "low" else "↑"
def _friendly(v): return v.replace("_", " ")


def canonical_state(name: str) -> str:
    return OSLIAN_STATE_ONTOLOGY.canonicalize(name) or \
        str(name).strip().lower().replace(" ", "_").replace("-", "_")


def _mechanism_chain(drug: Dict[str, Any]) -> str:
    medrt = drug["medrt"]
    return " → ".join(x for x in ["; ".join(medrt["has_moa"]), "; ".join(medrt["has_pe"])] if x)


def candidates(indication: str, targets: List[Dict], drugs: Dict[str, Any]) -> List[Dict[str, Any]]:
    wanted = {(canonical_state(t["variable"]), t["direction"]): t for t in targets}
    out = []
    for name, d in drugs.items():
        support = d["indications"].get(indication)
        if not support:
            continue
        matched = []
        for e in d["effects"]:
            t = wanted.get((canonical_state(e["variable"]), e["direction"]))
            if t:
                matched.append({"target": f"{_friendly(t['variable'])} {_arrow(t['direction'])}",
                                "canonical_state": canonical_state(t["variable"]), "medrt": e["medrt"]})
        out.append({"drug": name, "data": d, "support": support, "matched_targets": matched,
                    "mechanism_chain": _mechanism_chain(d)})
    return out


def _final_answer(g) -> str:
    if g["decision"] == "avoid":
        return "Do NOT recommend — contraindication/allergy conflict; clinician review required."
    if g["label_status"] == "extracted_unverified":
        return "Label loaded, but the dose rule is not human-validated — show label text only; patient-specific dosing blocked."
    if g["decision"] == "adjust":
        return "Show validated label dose WITH patient-specific adjustment note; clinician confirms."
    if g["decision"] == "caution":
        return "Validated label dose may be shown WITH warning; clinician confirms."
    return "Validated label dose may be shown; clinician confirms."


def _result_level(g) -> str:
    if g["decision"] == "avoid":
        return "Contraindicated · do not recommend"
    if g["patient_specific_dose_allowed"]:
        return "Validated label dose available"
    if not g.get("rule_validated", False):
        return "Label loaded · dose blocked pending validation"
    return "Dose blocked by safety gate"


def recommend(patient: PatientProfile, targets: List[Dict], indication: str,
              drugs: Dict[str, Any], scenario: Optional[str] = None) -> Dict[str, Any]:
    scenario = scenario or indication
    patient_flags = [f["flag"] for f in patient.flags()]
    results = []
    for cand in candidates(indication, targets, drugs):
        drug, d = cand["drug"], cand["data"]
        entry = d["label"]
        g = evaluate(patient, entry, indication)
        role = assign_clinical_role(drug, scenario, patient_flags, patient.symptoms)
        rule = g.get("dose_rule") or {}
        dose_text = rule.get("dose_text_verbatim") if g["dose_verbatim_displayable"] else None
        src = entry["source"]
        results.append({
            "drug": drug,
            "rxcui": d["rxcui"],
            "clinical_role": role,
            "mechanism_chain": cand["mechanism_chain"],
            "matched_targets": cand["matched_targets"],
            "indication_support": cand["support"],
            "loaded_product_type": entry["identifiers"].get("product_type"),
            "result_level": _result_level(g),
            "label_status": g["label_status"],
            "dose": {"verbatim": dose_text, "route": rule.get("route"),
                     "source_section": rule.get("source_section"),
                     "patient_specific_allowed": g["patient_specific_dose_allowed"]},
            "safety": {"decision": g["decision"], "risk_level": g["risk_level"],
                       "reasons": g["reasons"], "missing_patient_data": g["missing_patient_data"]},
            "evidence": [{"source": src.get("primary"), "set_id": src.get("set_id"),
                          "effective_date": src.get("effective_date"), "retrieved_at": src.get("retrieved_at")}],
            "body_effects": body_effects(d, [m["canonical_state"] for m in cand["matched_targets"]]),
            "final_answer": _final_answer(g),
        })
    # clinical appropriateness first, then how many treatment targets MED-RT's effects reach
    results.sort(key=lambda r: (r["clinical_role"]["rank_priority"], -len(r["matched_targets"]), r["drug"]))
    return {
        "target_states": [f"{_friendly(t['variable'])} {_arrow(t['direction'])}" for t in targets],
        "indication": indication,
        "patient": {"age": patient.age, "renal_label": patient.renal_label(),
                    "renal": patient.renal, "allergies": patient.allergies,
                    "meds": patient.current_medications, "flags": patient_flags,
                    "body_state": [{k: f[k] for k in ("organ", "variable", "direction", "detail")}
                                   for f in patient.findings()],
                    "aki": patient.aki},
        "candidates": results,
        "_disclaimer": ("DECISION SUPPORT ONLY. Drugs and mechanisms are from NLM MED-RT and FDA labels; "
                        "doses are label text and require human validation before any patient-specific "
                        "recommendation. Final clinical decision requires a licensed clinician."),
    }
