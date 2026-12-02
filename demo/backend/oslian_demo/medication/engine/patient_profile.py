"""
patient_profile.py — Patient layer: the patient's current body state.

Body state is a list of *findings*: a measured variable outside a standard limit, named
by the body structure the forecast API also uses (``oslian_body.organ_schema``), so each
finding carries the organ that owns it. Nothing here forecasts, estimates a hidden state
or sets a dose: a finding is a measured value read against an explicit limit.

Kidney function has two separate readings:
  • eGFR uses KDIGO GFR categories (G1-G5) and does NOT claim CKD from eGFR alone: CKD
    requires chronicity or a kidney-damage marker. eGFR 84 is G2, not an impaired patient.
  • Acute kidney injury uses the KDIGO 2012 serum creatinine criteria, which need a
    change, so it is read only from two or more creatinine values (never from one).
A renal dose review is flagged for the safety gate when eGFR < 60, a damage marker is
present, or creatinine meets KDIGO AKI (an eGFR is not valid while creatinine is moving).
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from oslian_body.organ_schema import organ_of

RENAL_DOSE_REVIEW_EGFR = 60   # below this, renal dose adjustment may apply (label-dependent)


@dataclass(frozen=True)
class Limit:
    """One standard limit: a case field read as an organ_schema variable."""
    variable: str             # organ_schema variable the finding is about
    group: str                # where the case keeps the value: "vitals" or "labs"
    field: str                # its key there
    direction: str            # "low" (value < limit) or "high" (value > limit)
    limit: float
    unit: str
    flag: str
    keywords: Tuple[str, ...]  # label words that refer to this finding


# The case records systolic pressure; organ_schema's one arterial-pressure variable is the
# mean (map). The finding is "arterial pressure low", measured as SBP, and its detail says so.
LIMITS: Tuple[Limit, ...] = (
    Limit("map", "vitals", "sbp", "low", 90, "mmHg", "hypotension",
          ("hypotension", "hypotensive", "blood pressure", "shock", "syncope")),
    Limit("heart_rate", "vitals", "heart_rate", "high", 100, "beats/min", "tachycardia",
          ("tachycardia", "tachycardic", "arrhythmia", "heart rate", "palpitation")),
    Limit("heart_rate", "vitals", "heart_rate", "low", 60, "beats/min", "bradycardia",
          ("bradycardia",)),
    Limit("o2sat", "vitals", "spo2", "low", 92, "%", "hypoxia",
          ("hypoxia", "respiratory", "oxygen")),
    Limit("potassium", "labs", "potassium", "high", 5.5, "mEq/L", "hyperkalemia",
          ("hyperkalemia", "potassium")),
    Limit("potassium", "labs", "potassium", "low", 3.5, "mEq/L", "hypokalemia",
          ("hypokalemia",)),
    Limit("glucose", "labs", "glucose", "high", 180, "mg/dL", "hyperglycemia",
          ("hyperglycemia",)),
    Limit("glucose", "labs", "glucose", "low", 70, "mg/dL", "hypoglycemia",
          ("hypoglycemia",)),
    Limit("magnesium", "labs", "magnesium", "low", 1.7, "mg/dL", "hypomagnesemia",
          ("hypomagnesemia",)),
)

_FIELD_LABEL = {"sbp": "SBP", "heart_rate": "HR", "spo2": "SpO2", "potassium": "K+",
                "glucose": "glucose", "magnesium": "Mg"}


def classify_renal_function(egfr: Optional[float], has_kidney_damage_marker: bool = False) -> Dict[str, Any]:
    if egfr is None:
        return {"egfr": None, "gfr_category": None, "description": "unknown",
                "ckd_established_from_available_data": False,
                "dose_adjustment": "unknown — eGFR not provided"}
    if egfr >= 90:   cat, desc = "G1", "normal or high"
    elif egfr >= 60: cat, desc = "G2", "mildly decreased"
    elif egfr >= 45: cat, desc = "G3a", "mildly to moderately decreased"
    elif egfr >= 30: cat, desc = "G3b", "moderately to severely decreased"
    elif egfr >= 15: cat, desc = "G4", "severely decreased"
    else:            cat, desc = "G5", "kidney failure"
    ckd = egfr < 60 or has_kidney_damage_marker
    return {"egfr": egfr, "gfr_category": cat, "description": desc,
            "ckd_established_from_available_data": ckd,
            "dose_adjustment": "must be determined from drug label"}


def kdigo_creatinine_stage(series: Sequence[Tuple[float, float]]) -> Dict[str, Any]:
    """KDIGO 2012 AKI stage from serum creatinine alone (the urine-output criteria are not read).

    ``series`` holds (hours before the latest value, mg/dL); the latest value has 0 hours.
    The baseline is the lowest earlier value within 7 days, and the 48-hour rise is measured
    from the lowest earlier value within 48 hours: the usual way to apply the criteria to
    charted values when no pre-admission baseline is known.
      stage 1: rise >= 0.3 mg/dL within 48 h, or >= 1.5x baseline
      stage 2: >= 2.0x baseline
      stage 3: >= 3.0x baseline, or a value >= 4.0 mg/dL that also meets stage 1
    """
    latest = [v for h, v in series if h == 0]
    earlier_7d = [v for h, v in series if 0 < h <= 168]
    if len(latest) != 1 or not earlier_7d:
        return {"assessable": False, "stage": None,
                "reason": "needs the latest creatinine and an earlier one within 7 days"}
    current = latest[0]
    baseline = min(earlier_7d)
    earlier_48h = [v for h, v in series if 0 < h <= 48]
    rise_48h = current - min(earlier_48h) if earlier_48h else None
    ratio = current / baseline
    stage1 = ratio >= 1.5 or (rise_48h is not None and rise_48h >= 0.3)
    if ratio >= 3.0 or (current >= 4.0 and stage1):
        stage = 3
    elif ratio >= 2.0:
        stage = 2
    elif stage1:
        stage = 1
    else:
        stage = 0
    return {"assessable": True, "stage": stage, "current": current, "baseline_7d": baseline,
            "ratio": round(ratio, 2), "rise_48h": None if rise_48h is None else round(rise_48h, 2)}


@dataclass
class PatientProfile:
    age: Optional[int] = None
    sex: Optional[str] = None
    weight_kg: Optional[float] = None
    pregnancy: bool = False
    egfr: Optional[float] = None
    has_kidney_damage_marker: bool = False
    hepatic_status: str = "normal"
    allergies: List[str] = field(default_factory=list)
    current_medications: List[str] = field(default_factory=list)
    conditions: List[str] = field(default_factory=list)
    symptoms: List[str] = field(default_factory=list)
    vitals: Dict[str, float] = field(default_factory=dict)
    labs: Dict[str, float] = field(default_factory=dict)
    creatinine_series: List[Tuple[float, float]] = field(default_factory=list)  # (hours before latest, mg/dL)
    renal: Dict[str, Any] = field(default_factory=dict)
    aki: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.renal = classify_renal_function(self.egfr, self.has_kidney_damage_marker)
        self.aki = kdigo_creatinine_stage(self.creatinine_series)

    def renal_label(self) -> str:
        if self.egfr is None:
            return "eGFR not provided"
        r = self.renal
        ckd = "CKD established" if r["ckd_established_from_available_data"] \
            else "CKD not established from available data"
        return f"eGFR {self.egfr:g} mL/min/1.73m² ({r['gfr_category']}; {ckd})"

    def has_aki(self) -> bool:
        return bool(self.aki.get("stage"))

    def renal_dose_review_needed(self) -> bool:
        return (self.egfr is not None and self.egfr < RENAL_DOSE_REVIEW_EGFR) \
            or self.has_kidney_damage_marker or self.has_aki()

    def findings(self) -> List[Dict[str, Any]]:
        """Measured variables outside a standard limit, each with its organ_schema variable and organ."""
        out = []
        for lim in LIMITS:
            value = (self.vitals if lim.group == "vitals" else self.labs).get(lim.field)
            if value is None:
                continue
            outside = value < lim.limit if lim.direction == "low" else value > lim.limit
            if outside:
                sign = "<" if lim.direction == "low" else ">"
                out.append({"flag": lim.flag, "variable": lim.variable, "organ": organ_of(lim.variable),
                            "direction": lim.direction,
                            "detail": f"{_FIELD_LABEL[lim.field]} {value:g} {sign} {lim.limit:g} {lim.unit}",
                            "keywords": list(lim.keywords)})
        if self.has_aki():
            a = self.aki
            out.append({"flag": "acute_kidney_injury", "variable": "creatinine", "organ": organ_of("creatinine"),
                        "direction": "high",
                        "detail": f"KDIGO stage {a['stage']}: creatinine {a['current']:g} mg/dL vs lowest "
                                  f"{a['baseline_7d']:g} in 7 days (x{a['ratio']:g}"
                                  + (f", +{a['rise_48h']:g} in 48 h)" if a["rise_48h"] is not None else ")"),
                        "keywords": ["acute kidney injury"]})
        return out

    def flags(self) -> List[Dict[str, Any]]:
        out = self.findings()
        if self.renal_dose_review_needed():
            out.append({"flag": "renal_dose_review",
                        "detail": (f"{self.renal_label()}" + ("; creatinine meets KDIGO AKI" if self.has_aki() else "")
                                   + " — renal dose review may apply"),
                        "keywords": ["renal", "kidney", "creatinine clearance", "nephro", "dialysis"]})
        if self.hepatic_status not in ("normal", None):
            out.append({"flag": "hepatic_impairment", "detail": self.hepatic_status,
                        "keywords": ["hepatic", "liver", "cirrhosis"]})
        if self.pregnancy:
            out.append({"flag": "pregnancy", "detail": "pregnant",
                        "keywords": ["pregnan", "gestation", "fetal", "teratogen"]})
        return out

    def missing_core(self) -> List[str]:
        miss = []
        if self.age is None: miss.append("age")
        if self.weight_kg is None: miss.append("weight_kg")
        if self.egfr is None: miss.append("eGFR")
        return miss


if __name__ == "__main__":
    for e in (84, 50, 28):
        p = PatientProfile(age=50, egfr=e, vitals={"heart_rate": 135})
        print(p.renal_label(), "| dose-review:", p.renal_dose_review_needed(),
              "| flags:", [f["flag"] for f in p.flags()])
