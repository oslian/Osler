"""
medrt_vocabulary.py — our words for what the official sources say.

Two translation tables, and nothing about any particular drug:
  • MED-RT physiologic effect (has_pe) -> the engine's body variable, direction and organ,
    so a drug's NLM-listed effects can be matched to an indication's targets and drawn.
  • FDA label wording -> a measured variable of the shared body structure, so the label's
    own sentence ("hyperkalemia", "tachycardia") becomes a measured effect with its quote.

A term the tables do not know is kept as text by the caller and simply not mapped.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

# MED-RT physiologic effect -> what it means on the body: (variable, direction, organs on
# the anatomy figure, organ label). One effect may mean more than one variable (a slower
# heart also needs less oxygen). Variables are the treatment targets of case_targets.py or
# measured variables of the shared body structure; an effect with no clear variable is
# left out rather than stretched.
_V = ("blood_vessels",)
_PE: Dict[str, List[Tuple[str, str, Tuple[str, ...], str]]] = {
    "Decreased Blood Pressure": [("systemic_BP", "low", _V, "blood vessels")],
    "Increased Blood Pressure": [("systemic_BP", "high", _V, "blood vessels")],
    "Arterial Vasodilation": [("afterload", "low", _V, "blood vessels")],
    "Systemic Arterial Vasodilation": [("afterload", "low", _V, "blood vessels")],
    "Muscular Arterial Vasodilation": [("afterload", "low", _V, "blood vessels")],
    "Venous Vasodilation": [("preload", "low", _V, "blood vessels")],
    "Systemic Venous Vasodilation": [("preload", "low", _V, "blood vessels")],
    "Arterial Vasoconstriction": [("vasoconstriction", "high", _V, "blood vessels")],
    "Systemic Arterial Vasoconstriction": [("vasoconstriction", "high", _V, "blood vessels")],
    "Cerebral Arterial Vasoconstriction": [("cranial_vasodilation", "low", ("brain",), "brain")],
    "Negative Chronotropy": [("heart_rate", "low", ("heart",), "heart"),
                             ("myocardial_oxygen_demand", "low", ("heart",), "heart")],
    "Negative Inotropy": [("myocardial_oxygen_demand", "low", ("heart",), "heart")],
    "Positive Chronotropy": [("heart_rate", "high", ("heart",), "heart")],
    "Decreased Intravascular Volume": [("preload", "low", _V, "blood vessels"),
                                       ("fluid_overload", "low", _V, "blood vessels")],
    "Increased Intravascular Volume": [("hypovolemia", "low", _V, "blood vessels")],
    "Increased Diuresis": [("fluid_overload", "low", ("kidneys",), "kidneys"),
                           ("urine_output", "high", ("kidneys",), "kidneys")],
    "Decreased Renal K+ Excretion": [("potassium", "high", ("kidneys",), "kidneys")],
    "Decreased Distal Tubule K+ Excretion": [("potassium", "high", ("kidneys",), "kidneys")],
    "Decreased Collecting Duct K+ Excretion": [("potassium", "high", ("kidneys",), "kidneys")],
    "Increased Distal Tubule K+ Excretion": [("potassium", "low", ("kidneys",), "kidneys")],
    "Increased Loop of Henle K+ Excretion": [("potassium", "low", ("kidneys",), "kidneys")],
    "Increased Renal Mg++ Excretion": [("magnesium", "low", ("kidneys",), "kidneys")],
    "Increased Loop of Henle Mg++ Excretion": [("magnesium", "low", ("kidneys",), "kidneys")],
    "Bronchodilation": [("bronchospasm", "low", ("lungs",), "lungs"),
                        ("airflow_resistance", "low", ("lungs",), "lungs")],
    "Bronchoconstriction": [("bronchospasm", "high", ("lungs",), "lungs")],
    "Decreased Tracheo-Bronchial Mucosal Edema": [("airflow_resistance", "low", ("lungs",), "lungs")],
    "Decreased Medullary Respiratory Drive": [("respiratory_rate", "low", ("lungs",), "lungs")],
    "Increased Medullary Respiratory Drive": [("respiratory_rate", "high", ("lungs",), "lungs")],
    "Inhibition Gastric Acid Secretion": [("gastric_acid", "low", ("stomach",), "stomach")],
    "Decreased Platelet Aggregation": [("platelet_aggregation", "low", (), "blood")],
    "Decreased Thromboxane Activity": [("platelet_aggregation", "low", (), "blood")],
    "Decreased Thromboxane Production": [("platelet_aggregation", "low", (), "blood")],
    "Decreased Coagulation Factor Activity": [("coagulation_cascade", "low", (), "blood"),
                                              ("clot_propagation_risk", "low", (), "blood")],
    "Decreased Coagulation Activity": [("coagulation_cascade", "low", (), "blood"),
                                       ("clot_propagation_risk", "low", (), "blood")],
    "Decreased Coagulation Factor Concentration": [("coagulation_cascade", "low", (), "blood"),
                                                   ("clot_propagation_risk", "low", (), "blood")],
    "Decreased Cell Wall Synthesis & Repair": [("infection_load", "low", (), "whole body")],
    "Decreased Cell Wall Integrity": [("infection_load", "low", (), "whole body")],
    "Decreased Prostaglandin Production": [("inflammation", "low", (), "whole body"),
                                           ("pain_perception", "low", ("brain",), "brain")],
    "Decreased Prostaglandin Activity": [("inflammation", "low", (), "whole body"),
                                         ("pain_perception", "low", ("brain",), "brain")],
    "Analgesia": [("pain_perception", "low", ("brain",), "brain")],
    "Decreased Histamine Activity": [("histamine_release", "low", (), "skin")],
    "Decreased Histamine Release": [("histamine_release", "low", (), "skin")],
    "Decreased Glycogenolysis": [("blood_glucose_elevation", "low", ("pancreas",), "pancreas")],
    "Increased Glucose Transport into Cells": [("blood_glucose_elevation", "low", ("pancreas",), "pancreas")],
    "Increased Glycogenesis": [("blood_glucose_elevation", "low", ("pancreas",), "pancreas")],
}

# label wording -> (measured variable, direction). Variables are organ_schema variables
# the patient profile has limits for.
_LABEL_TERMS: List[Tuple[re.Pattern, str, str]] = [
    (re.compile(p, re.I), variable, direction) for p, variable, direction in [
        (r"\bhyperkal[ae]mia\b", "potassium", "high"),
        (r"\bhypokal[ae]mia\b", "potassium", "low"),
        (r"\bhypotension\b", "map", "low"),
        # "hypertension" alone is mostly the condition treated or studied, so only wording
        # that states a rise counts
        (r"\b(?:rebound hypertension|hypertensive (?:crisis|crises|episodes?|reactions?)|"
         r"(?:new[- ]onset|worsening) of (?:pre-?existing )?hypertension|"
         r"increases? in blood pressure|blood pressure increases?|increased blood pressure)\b", "map", "high"),
        (r"\btachycardia\b", "heart_rate", "high"),
        (r"\bbradycardia\b", "heart_rate", "low"),
        (r"\bhypoglyc[ae]mia\b", "glucose", "low"),
        (r"\bhyperglyc[ae]mia\b", "glucose", "high"),
        (r"\bhypomagnes[ae]mia\b", "magnesium", "low"),
        (r"\b(?:increase[sd]? in serum creatinine|serum creatinine (?:increase|elevation)s?|"
         r"elevat\w* (?:serum )?creatinine|acute kidney injury|acute renal failure)\b", "creatinine", "high"),
        (r"\bhypox(?:ia|emia)\b", "o2sat", "low"),
    ]
]

# label sections that state what a drug may do (not what it treats)
_SAFETY_SECTIONS = ("boxed_warning", "warnings_and_precautions", "adverse_reactions")

# A mention whose clause frames it as the patient's condition ("use with caution in patients
# with hypertension", "history of hypertension") says nothing about what the drug does.
_CONDITION_CONTEXT = re.compile(
    r"\b(?:patients? (?:with|who have|having)|history of|treated (?:only )?for|risk factors?|"
    r"underlying|pre-?existing|uncontrolled|in (?:uncomplicated|mild|moderate|severe|essential) )", re.I)


# ... or as what the drug is given for ("infusion (for hypotension associated with septic shock)")
_GIVEN_FOR = re.compile(r"\b(?:for|treatment of|treating)\s*$", re.I)


def _is_condition(text: str, start: int) -> bool:
    clause_start = max(text.rfind(". ", 0, start), text.rfind("; ", 0, start), start - 120)
    before = text[max(clause_start, 0):start]
    return bool(_CONDITION_CONTEXT.search(before) or _GIVEN_FOR.search(before))


def _sentence(text: str, start: int, end: int, width: int = 160) -> str:
    """The label sentence around a match, trimmed to `width` characters on each side."""
    sentence_start = text.rfind(". ", 0, start) + 2
    left = max(sentence_start, start - width, 0)
    if left > sentence_start:                       # cut inside a sentence: start at a word
        left = text.find(" ", left, start) + 1 or left
    stop = text.find(". ", end)
    right = min(stop + 1 if stop != -1 else len(text), end + width)
    if right < len(text) and text[right - 1] != ".":  # and end at one
        right = text.rfind(" ", end, right) if text.rfind(" ", end, right) != -1 else right
    snippet = text[left:right].strip()
    return ("…" if left > 0 and text[left - 2:left] != ". " else "") + snippet + \
        ("…" if right < len(text) and text[right - 1] != "." else "")


def label_measured_effects(sections: Dict[str, str]) -> List[Dict[str, Any]]:
    """Each (variable, direction) the label's safety sections name as something the drug may
    do, once, with the first sentence that names it, verbatim."""
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for section in _SAFETY_SECTIONS:
        text = sections.get(section) or ""
        for pattern, variable, direction in _LABEL_TERMS:
            if (variable, direction) in out:
                continue
            m = next((m for m in pattern.finditer(text) if not _is_condition(text, m.start())), None)
            if m:
                out[(variable, direction)] = {"variable": variable, "direction": direction,
                                              "label_section": section,
                                              "label_phrase": _sentence(text, m.start(), m.end())}
    return list(out.values())


def mapped_effects(physiologic_effects: List[str]) -> List[Dict[str, Any]]:
    """The MED-RT effects this table can place on the body, each naming its MED-RT term."""
    out = []
    for pe in physiologic_effects:
        for variable, direction, organs, organ in _PE.get(pe, []):
            out.append({"variable": variable, "direction": direction, "organs": list(organs),
                        "organ": organ, "medrt": pe})
    return out
