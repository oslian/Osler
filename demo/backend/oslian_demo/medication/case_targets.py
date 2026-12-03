"""
case_targets.py — bridge from a clinical indication to the physiological target
states that the pharmacology reasoning engine (reasoning_engine.recommend) needs.

A "target" is {organ, variable, direction}. Which drugs are candidates is decided by the
official sources (medrt_conditions and label_terms below); the targets only explain the
choice: the reasoning engine maps target variables and a drug's MED-RT physiologic
effects (translated in engine/medrt_vocabulary.py) through the shared state ontology and
lists the targets a drug's effects reach in the requested direction.
"""
from __future__ import annotations
from typing import Dict, List, Tuple

# canonical_indication -> {"targets": [...], "aliases": [...], "label": human title,
#   "medrt_conditions": NLM MED-RT condition names whose may_treat or may_prevent drugs are candidates,
#   "label_terms": words the drug's FDA label Indications and Usage must contain}
# A drug is a candidate only when both sources agree (see engine/drug_sources.py).
# direction: "low" = push the variable down, "high" = push it up.
INDICATIONS: Dict[str, Dict] = {
    "acute coronary syndrome": {
        "medrt_conditions": ["Myocardial Infarction", "Angina, Unstable"],
        "label_terms": ["myocardial infarction", "acute coronary syndrome", "unstable angina"],
        "label": "Acute coronary syndrome (ACS / heart attack)",
        "aliases": ["acs", "heart attack", "mi", "myocardial infarction", "stemi", "nstemi"],
        "scenario": "acs",
        "targets": [
            {"organ": "heart", "variable": "myocardial_oxygen_demand", "direction": "low"},
            {"organ": "blood", "variable": "platelet_aggregation", "direction": "low"},
            {"organ": "blood", "variable": "clot_propagation_risk", "direction": "low"},
        ],
    },
    "stable angina": {
        "medrt_conditions": ["Angina Pectoris", "Angina, Stable"],
        "label_terms": ["angina"],
        "label": "Stable angina",
        "aliases": ["angina", "anginal pain", "chronic angina"],
        "scenario": "angina",
        "targets": [
            {"organ": "heart", "variable": "myocardial_oxygen_demand", "direction": "low"},
            {"organ": "heart", "variable": "preload", "direction": "low"},
        ],
    },
    "asthma": {
        "medrt_conditions": ["Asthma", "Bronchial Spasm"],
        "label_terms": ["asthma", "bronchospasm"],
        "label": "Asthma / acute bronchospasm",
        "aliases": ["bronchospasm", "asthma attack", "wheezing", "reactive airway"],
        "scenario": "asthma",
        "targets": [
            {"organ": "lung", "variable": "bronchospasm", "direction": "low"},
            {"organ": "lung", "variable": "airflow_resistance", "direction": "low"},
        ],
    },
    "gerd": {
        "medrt_conditions": ["Gastroesophageal Reflux"],
        "label_terms": ["gastroesophageal reflux", "gerd", "erosive esophagitis", "heartburn"],
        "label": "GERD / acid-peptic disease",
        "aliases": ["gastroesophageal reflux disease", "reflux", "heartburn",
                    "peptic ulcer", "dyspepsia", "gastritis"],
        "scenario": "gerd",
        "targets": [
            {"organ": "gi", "variable": "gastric_acid", "direction": "low"},
        ],
    },
    "hypertension": {
        "medrt_conditions": ["Hypertension"],
        "label_terms": ["hypertension"],
        "label": "Hypertension",
        "aliases": ["htn", "high blood pressure", "elevated bp"],
        "scenario": "hypertension",
        "targets": [
            {"organ": "heart", "variable": "systemic_BP", "direction": "low"},
            {"organ": "heart", "variable": "afterload", "direction": "low"},
        ],
    },
    "anaphylaxis": {
        "medrt_conditions": ["Anaphylaxis"],
        "label_terms": ["anaphyla"],
        "label": "Anaphylaxis / acute allergic reaction",
        "aliases": ["allergic reaction", "allergy", "hives", "urticaria", "angioedema"],
        "scenario": "anaphylaxis",
        "targets": [
            {"organ": "skin", "variable": "histamine_release", "direction": "low"},
            {"organ": "vessel", "variable": "vasoconstriction", "direction": "high"},
            {"organ": "lung", "variable": "bronchospasm", "direction": "low"},
        ],
    },
    "migraine": {
        "medrt_conditions": ["Migraine Disorders"],
        "label_terms": ["migraine"],
        "label": "Migraine",
        "aliases": ["migraine headache", "headache"],
        "scenario": "migraine",
        "targets": [
            {"organ": "vessel", "variable": "cranial_vasodilation", "direction": "low"},
            {"organ": "brain", "variable": "neurogenic_inflammation", "direction": "low"},
        ],
    },
    "venous thromboembolism": {
        "medrt_conditions": ["Venous Thrombosis", "Pulmonary Embolism"],
        "label_terms": ["deep vein thrombosis", "deep venous thrombosis", "pulmonary embolism", "venous thromboembolism", "venous thrombosis"],
        "label": "Venous thromboembolism (DVT / PE)",
        "aliases": ["dvt", "pe", "pulmonary embolism", "deep vein thrombosis", "thrombosis"],
        "scenario": "vte",
        "targets": [
            {"organ": "blood", "variable": "clot_propagation_risk", "direction": "low"},
            {"organ": "blood", "variable": "coagulation_cascade", "direction": "low"},
        ],
    },
    "bacterial infection": {
        "medrt_conditions": ["Bacterial Infections", "Sepsis"],
        "label_terms": ["infection", "septicemia", "sepsis"],
        "label": "Bacterial infection / sepsis",
        "aliases": ["sepsis", "infection", "pneumonia", "uti", "cellulitis", "bacteremia"],
        "scenario": "infection",
        "targets": [
            {"organ": "*", "variable": "infection_load", "direction": "low"},
            {"organ": "*", "variable": "bacterial_pathogen", "direction": "low"},
        ],
    },
    "acute pain": {
        "medrt_conditions": ["Pain", "Acute Pain"],
        "label_terms": ["pain"],
        "label": "Acute pain",
        "aliases": ["pain", "severe pain"],
        "scenario": "pain",
        "targets": [
            {"organ": "brain", "variable": "pain_perception", "direction": "low"},
        ],
    },
    "inflammation": {
        "medrt_conditions": ["Fever", "Inflammation"],
        "label_terms": ["fever", "pyrexia", "inflammation", "inflammatory conditions", "arthritis"],
        "label": "Inflammation / fever",
        "aliases": ["fever", "inflammatory pain", "musculoskeletal pain"],
        "scenario": "inflammation",
        "targets": [
            {"organ": "*", "variable": "inflammation", "direction": "low"},
        ],
    },
    "acute heart failure": {
        "medrt_conditions": ["Heart Failure", "Pulmonary Edema"],
        "label_terms": ["acute pulmonary edema", "edema associated with congestive heart failure", "acute myocardial infarction with heart failure", "decompensated heart failure", "congestive heart failure associated with acute myocardial infarction"],
        "label": "Acute heart failure / fluid overload",
        "aliases": ["fluid overload", "pulmonary edema", "chf", "congestive heart failure",
                    "volume overload"],
        "scenario": "ahf",
        "targets": [
            {"organ": "heart", "variable": "preload", "direction": "low"},
            {"organ": "lung", "variable": "pulmonary_edema", "direction": "low"},
            {"organ": "*", "variable": "fluid_overload", "direction": "low"},
        ],
    },
    "hypovolemic shock": {
        "medrt_conditions": ["Hypovolemia", "Shock"],
        "label_terms": ["hypovolemi", "shock", "plasma volume", "volume replacement", "volume expansion"],
        "label": "Hypovolemia / shock",
        "aliases": ["shock", "dehydration", "hypovolemia", "hemorrhagic shock"],
        "scenario": "shock",
        "targets": [
            {"organ": "*", "variable": "hypovolemia", "direction": "low"},
            {"organ": "*", "variable": "perfusion", "direction": "high"},
        ],
    },
    "hypoxia": {
        "medrt_conditions": ["Hypoxia", "Respiratory Insufficiency"],
        "label_terms": ["hypoxi", "oxygen deficiency", "respiratory insufficiency"],
        "label": "Hypoxia / respiratory failure",
        "aliases": ["respiratory failure", "hypoxemia", "low oxygen", "desaturation"],
        "scenario": "hypoxia",
        "targets": [
            {"organ": "*", "variable": "hypoxia", "direction": "low"},
            {"organ": "lung", "variable": "gas_exchange", "direction": "high"},
        ],
    },
    "hyperglycemia": {
        "medrt_conditions": ["Hyperglycemia", "Diabetic Ketoacidosis"],
        "label_terms": ["glycemic control", "hyperglycemia", "diabetic ketoacidosis", "diabetes mellitus"],
        "label": "Hyperglycemia / DKA",
        "aliases": ["dka", "diabetic ketoacidosis", "high blood sugar", "diabetes"],
        "scenario": "hyperglycemia",
        "targets": [
            {"organ": "pancreas", "variable": "blood_glucose_elevation", "direction": "low"},
        ],
    },
}

# Reverse alias index, built once.
_ALIAS_TO_CANON: Dict[str, str] = {}
for _canon, _spec in INDICATIONS.items():
    _ALIAS_TO_CANON[_canon] = _canon
    for _a in _spec["aliases"]:
        _ALIAS_TO_CANON[_a.lower()] = _canon


def list_indications() -> List[Dict[str, str]]:
    """For the UI dropdown: [{value, label}, ...] sorted by label."""
    rows = [{"value": k, "label": v["label"]} for k, v in INDICATIONS.items()]
    return sorted(rows, key=lambda r: r["label"])


def resolve(indication: str) -> str | None:
    """Normalize a free-text indication to a canonical key, or None if unknown."""
    if not indication:
        return None
    q = indication.strip().lower()
    if q in _ALIAS_TO_CANON:
        return _ALIAS_TO_CANON[q]
    # loose contains-match as a fallback
    for alias, canon in _ALIAS_TO_CANON.items():
        if alias in q or q in alias:
            return canon
    return None


def targets_for(indication: str) -> Tuple[List[Dict], str, str]:
    """
    Returns (targets, canonical_indication, scenario).
    Raises KeyError-free: unknown indication -> ([], indication, "").
    """
    canon = resolve(indication)
    if not canon:
        return [], indication, ""
    spec = INDICATIONS[canon]
    return spec["targets"], canon, spec.get("scenario", canon)

