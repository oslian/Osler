"""
body_effects.py — what a candidate drug does to the body, grouped for the reader.

Three groups, each item a body variable, its direction and the organs it sits in:
  • treats     — the drug's NLM MED-RT physiologic effects that reach this case's treatment
                 targets (an antihypertensive: blood pressure ↓)
  • also       — its other MED-RT physiologic effects our vocabulary can place on the body
  • may_change — what its FDA label's warnings and adverse reactions say it can do to a
                 measured value ("hyperkalemia": potassium ↑), with the label's sentence

Every item keeps its source. Nothing here is a forecast, a dose or a hand estimate.
"""
from __future__ import annotations
from typing import Any, Dict, List

from oslian_body.organ_schema import organ_of

from ...shared.ontology import OSLIAN_STATE_ONTOLOGY


def _key(variable: str) -> str:
    return OSLIAN_STATE_ONTOLOGY.canonicalize(variable) or \
        str(variable).strip().lower().replace(" ", "_").replace("-", "_")


def _item(variable: str, direction: str, organs: List[str], organ: str, source: str) -> Dict[str, Any]:
    return {"variable": variable, "state": _key(variable), "label": variable.replace("_", " "),
            "direction": direction, "arrow": "↓" if direction == "low" else "↑",
            "organ": organ, "organs": organs, "sources": [source]}


def body_effects(drug: Dict[str, Any], matched_states: List[str]) -> Dict[str, List[Dict[str, Any]]]:
    """``matched_states`` are the canonical states of this case's targets the drug reached."""
    hit = set(matched_states)
    treats: List[Dict[str, Any]] = []
    also: List[Dict[str, Any]] = []
    seen: Dict[tuple, Dict[str, Any]] = {}
    for e in drug["effects"]:
        source = f"NLM MED-RT: {e['medrt']}"
        key = (_key(e["variable"]), e["direction"])
        if key in seen:                      # two MED-RT effects that mean the same thing
            seen[key]["sources"].append(source)
            continue
        item = seen[key] = _item(e["variable"], e["direction"], e["organs"], e["organ"], source)
        (treats if item["state"] in hit else also).append(item)
    may = []
    for e in drug["label"].get("measured_effects", []):
        section = e["label_section"].replace("_", " ")
        source = f"FDA label, {section}: “{e['label_phrase']}”"
        key = (_key(e["variable"]), e["direction"])
        if key in seen:                      # the label states an effect MED-RT already lists
            seen[key]["sources"].append(source)
            continue
        organ = organ_of(e["variable"])
        may.append(_item(e["variable"], e["direction"], [organ], organ.replace("_", " "), source))
    return {"treats": treats, "also": also, "may_change": may}
