"""
body_effects.py — what a candidate drug does to the body, grouped for the reader.

Three groups, each item a body variable, its direction and the organ it sits in:
  • treats     — the drug's mechanism effects that hit this case's treatment targets
                 (an antihypertensive: blood pressure ↓)
  • also       — its other mechanism effects (lisinopril: angiotensin II ↓, afterload ↓)
  • may_change — effects outside the treatment the knowledge says can happen: the label's
                 ``measured_effects`` (quoted) and the drug's ``toxic_effects`` in
                 drugs_pkpd.json (hand-authored estimates). The same variable and direction
                 from both is one item with both sources.

Every item keeps its source, so an estimate is never shown as a label statement. Nothing
here is a forecast or a dose: it is what the knowledge files say the drug moves.

Each item also names the organ_schema organs it sits in (``organs``), so the anatomy figure
can draw it. drugs_pkpd.json names organs in its own short vocabulary; blood, skin and the
whole body ("*") are not organs in the schema, so those items carry no organ and are listed
beside the figure instead of drawn on it.
"""
from __future__ import annotations
from typing import Any, Dict, List, Optional

from oslian_body.organ_schema import CANONICAL_ORGAN_VARIABLES, organ_of

from ...shared.ontology import OSLIAN_STATE_ONTOLOGY

_ESTIMATE = "mechanism estimate (drugs_pkpd.json, unreviewed)"

# drugs_pkpd.json organ -> organ_schema organs. An organ the table does not know is an error,
# so a new drug entry cannot silently fall off the figure.
_PKPD_ORGANS: Dict[str, tuple] = {
    "heart": ("heart",), "vessel": ("blood_vessels",), "lung": ("lungs",),
    "gi": ("stomach", "intestines"), "brain": ("brain",), "pancreas": ("pancreas",),
    "blood": (), "skin": (), "*": (),
}


def _schema_organs(organ: str) -> List[str]:
    if organ in CANONICAL_ORGAN_VARIABLES:
        return [organ]
    return list(_PKPD_ORGANS[organ])


def _key(variable: str) -> str:
    """One name per body variable across the two vocabularies (systemic_BP and map are one).

    The same rule as the matched targets' ``canonical_state`` in reasoning_engine.
    """
    return OSLIAN_STATE_ONTOLOGY.canonicalize(variable) or \
        str(variable).strip().lower().replace(" ", "_").replace("-", "_")


def _direction(effect: Dict[str, Any]) -> str:
    return effect.get("direction") or ("low" if effect.get("max_delta", 0) < 0 else "high")


def _item(variable: str, direction: str, organ: str, source: str) -> Dict[str, Any]:
    return {"variable": variable, "state": _key(variable), "label": variable.replace("_", " "),
            "direction": direction,
            "arrow": "↓" if direction == "low" else "↑",
            "organ": "whole body" if organ == "*" else organ.replace("_", " "),
            "organs": _schema_organs(organ), "sources": [source]}


def body_effects(drug_data: Dict[str, Any], label_entry: Optional[Dict[str, Any]],
                 matched_states: List[str]) -> Dict[str, List[Dict[str, Any]]]:
    """``matched_states`` are the canonical states of this case's targets the drug hit."""
    hit = set(matched_states)
    treats: List[Dict[str, Any]] = []
    also: List[Dict[str, Any]] = []
    for e in drug_data.get("state_effects", []):
        item = _item(e["variable"], _direction(e), e["organ"], _ESTIMATE)
        (treats if _key(e["variable"]) in hit else also).append(item)

    may: Dict[tuple, Dict[str, Any]] = {}
    for e in (label_entry or {}).get("measured_effects", []) or []:
        section = e["label_section"].replace("_", " ")
        item = _item(e["variable"], e["direction"], organ_of(e["variable"]),
                     f"label, {section}: “{e['label_phrase']}”")
        may[(_key(e["variable"]), e["direction"])] = item
    for e in drug_data.get("toxic_effects", []):
        key = (_key(e["variable"]), _direction(e))
        if key in may:
            may[key]["sources"].append(_ESTIMATE)
        else:
            may[key] = _item(e["variable"], _direction(e), e["organ"], _ESTIMATE)
    return {"treats": treats, "also": also, "may_change": list(may.values())}
