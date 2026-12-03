"""
fda_label.py — one FDA label (an openFDA drug/label record) as the engine's label entry.

Sections are kept verbatim. The dose is the label's Dosage and Administration text inside a
dose rule whose structured fields stay null and require human validation: the engine never
turns label text into a patient-specific dose on its own.
"""
from __future__ import annotations

import re
from datetime import date
from typing import Any, Dict

# openFDA field -> our section. Labels in the older (non-PLR) format split warnings,
# precautions and the special populations across separate fields; they are joined here.
_SECTIONS = {
    "indications_and_usage": "indications_and_usage",
    "dosage_and_administration": "dosage_and_administration",
    "contraindications": "contraindications",
    "boxed_warning": "boxed_warning",
    "warnings_and_cautions": "warnings_and_precautions",
    "warnings_and_precautions": "warnings_and_precautions",
    "warnings": "warnings_and_precautions",
    "precautions": "warnings_and_precautions",
    "adverse_reactions": "adverse_reactions",
    "drug_interactions": "drug_interactions",
    "use_in_specific_populations": "use_in_specific_populations",
    "geriatric_use": "use_in_specific_populations",
    "pediatric_use": "use_in_specific_populations",
    "nursing_mothers": "use_in_specific_populations",
    "pregnancy": "pregnancy",
}

_SALT_WORDS = {
    "hydrochloride", "hcl", "sulfate", "sulphate", "sodium", "potassium", "calcium",
    "tartrate", "succinate", "besylate", "besilate", "mesylate", "mesilate", "tosylate",
    "maleate", "fumarate", "citrate", "phosphate", "acetate", "hydrobromide", "bromide",
    "bitartrate", "dihydrochloride", "monohydrate", "valerate", "propionate", "decanoate",
    "palmitate", "nitrate", "gluconate", "lactate", "hyclate", "disodium", "dipropionate",
    "xinafoate",
}


def base_name(name: str) -> str:
    """Collapse salt/ester variants to the base ingredient: 'metoprolol succinate' -> 'metoprolol'."""
    n = re.sub(r"[^a-z0-9; ]", " ", (name or "").lower())
    toks = re.sub(r"\s+", " ", n).strip().split()
    while len(toks) > 1 and toks[-1] in _SALT_WORDS:
        toks.pop()
    return " ".join(toks)


def parse_label_record(rec: Dict[str, Any], ingredient: str) -> Dict[str, Any]:
    openfda = rec.get("openfda", {})
    first = lambda k: (openfda.get(k) or [None])[0]

    sections: Dict[str, str] = {}
    for raw_key, our_key in _SECTIONS.items():
        v = rec.get(raw_key)
        if v:
            text = (" ".join(v) if isinstance(v, list) else str(v)).strip()
            sections[our_key] = f"{sections[our_key]} {text}" if our_key in sections else text

    # A medical gas label (oxygen) has no Indications section: its required use statement
    # ("for oxygen deficiency and resuscitation", 21 CFR 201.161) is on the container label.
    if "indications_and_usage" not in sections and rec.get("package_label_principal_display_panel"):
        sections["package_label"] = " ".join(rec["package_label_principal_display_panel"]).strip()

    eff = rec.get("effective_time")
    dose_text = sections.get("dosage_and_administration")
    dose_rules = [{
        "indication": None, "population": "adult", "route": first("route"),
        "dose_text_verbatim": dose_text,
        "structured_extraction": {"dose_value": None, "dose_unit": None, "frequency": None, "maximum": None},
        "requires_human_validation": True, "source_section": "Dosage and Administration",
    }] if dose_text else []

    return {
        "source": {"primary": "openFDA / DailyMed (FDA SPL)", "database": "DailyMed",
                   "label_type": "FDA SPL", "set_id": rec.get("set_id"), "spl_id": rec.get("id"),
                   "effective_date": (f"{eff[:4]}-{eff[4:6]}-{eff[6:8]}" if eff and len(eff) >= 8 else eff),
                   "retrieved_at": date.today().isoformat()},
        "identifiers": {"generic_name": ingredient,
                        "brand_name": openfda.get("brand_name", []),
                        "substance_name": openfda.get("substance_name", []),
                        "product_type": first("product_type"),
                        "pharm_class": openfda.get("pharm_class_epc", []),
                        "route": openfda.get("route", [])},
        "label_sections": sections,
        "dose_rules": dose_rules,
        "validation_status": "extracted_unverified",
        "has_boxed_warning": "boxed_warning" in sections,
    }


def indication_text(sections: Dict[str, str]) -> str:
    """What the label says the drug is for: Indications and Usage, or a medical gas's
    container use statement."""
    return sections.get("indications_and_usage") or sections.get("package_label", "")
