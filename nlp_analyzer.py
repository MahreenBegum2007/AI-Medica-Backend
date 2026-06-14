"""
NLP pipeline for medical report analysis.
Uses ClinicalBERT (HuggingFace) for medical NER + a rule-based
biomarker extractor to detect diseases and suggest medications.
"""

import re
from transformers import pipeline, AutoTokenizer, AutoModelForTokenClassification

# ── Load once at startup ──────────────────────────────────────────────────────
NER_MODEL = "samrawal/bert-base-uncased_clinical-ner"

_ner_pipeline = None

def get_ner_pipeline():
    global _ner_pipeline
    if _ner_pipeline is None:
        print("Loading ClinicalBERT NER model...")
        tokenizer = AutoTokenizer.from_pretrained(NER_MODEL)
        model = AutoModelForTokenClassification.from_pretrained(NER_MODEL)
        _ner_pipeline = pipeline("ner", model=model, tokenizer=tokenizer,
                                  aggregation_strategy="simple")
    return _ner_pipeline


# ── Biomarker regex patterns ──────────────────────────────────────────────────
BIOMARKER_PATTERNS = {
    "Fasting Glucose":   (r"(?:fasting\s+)?glucose[:\s]+(\d+\.?\d*)\s*mg/dL", 70, 100),
    "HbA1c":             (r"hba1c[:\s]+(\d+\.?\d*)\s*%", 4.0, 5.7),
    "LDL Cholesterol":   (r"ldl[:\s]+(\d+\.?\d*)\s*mg/dL", 0, 100),
    "HDL Cholesterol":   (r"hdl[:\s]+(\d+\.?\d*)\s*mg/dL", 40, 999),
    "Total Cholesterol": (r"total\s+cholesterol[:\s]+(\d+\.?\d*)\s*mg/dL", 0, 200),
    "Hemoglobin":        (r"hemoglobin[:\s]+(\d+\.?\d*)\s*g/dL", 12.0, 17.5),
    "WBC":               (r"wbc[:\s]+(\d+\.?\d*)", 4000, 11000),
    "Creatinine":        (r"creatinine[:\s]+(\d+\.?\d*)\s*mg/dL", 0.6, 1.2),
    "TSH":               (r"tsh[:\s]+(\d+\.?\d*)\s*mIU/L", 0.4, 4.0),
}


# ── Disease → medication mapping ──────────────────────────────────────────────
MEDICATION_MAP = {
    "diabetes": [
        {"name": "Metformin",    "dose": "500mg · Twice daily",  "note": "First-line — take with meals"},
        {"name": "Sitagliptin",  "dose": "100mg · Once daily",   "note": "DPP-4 inhibitor"},
        {"name": "Atorvastatin", "dose": "10mg · At bedtime",    "note": "Metabolic syndrome risk"},
    ],
    "hypertension": [
        {"name": "Amlodipine",   "dose": "5mg · Once daily",     "note": "Calcium channel blocker"},
        {"name": "Losartan",     "dose": "50mg · Once daily",    "note": "ARB — kidney protective"},
        {"name": "Hydrochlorothiazide", "dose": "12.5mg · Morning", "note": "Thiazide diuretic"},
    ],
    "anemia": [
        {"name": "Ferrous Sulfate", "dose": "325mg · Twice daily", "note": "Take with vitamin C"},
        {"name": "Folic Acid",      "dose": "5mg · Once daily",    "note": "B-vitamin supplement"},
        {"name": "Vitamin B12",     "dose": "1000mcg · Once daily","note": "If B12 deficiency suspected"},
    ],
    "hypothyroidism": [
        {"name": "Levothyroxine", "dose": "50mcg · Once daily",  "note": "Take 30 min before breakfast"},
    ],
    "hyperlipidemia": [
        {"name": "Atorvastatin",  "dose": "20mg · At bedtime",   "note": "Monitor liver enzymes"},
        {"name": "Ezetimibe",     "dose": "10mg · Once daily",   "note": "Adjunct lipid lowering"},
    ],
    "default": [
        {"name": "Paracetamol",   "dose": "500mg · As needed",   "note": "Symptomatic relief"},
    ],
}

DISEASE_RULES = [
    ("diabetes",       ["glucose", "hba1c", "sugar", "diabetic", "insulin"]),
    ("hypertension",   ["hypertension", "blood pressure", "systolic", "diastolic", "bp"]),
    ("anemia",         ["hemoglobin", "anemia", "hematocrit", "iron deficiency", "ferritin"]),
    ("hypothyroidism", ["tsh", "thyroid", "hypothyroid", "t3", "t4"]),
    ("hyperlipidemia", ["cholesterol", "ldl", "hdl", "triglyceride", "lipid"]),
]


# ── Helpers ───────────────────────────────────────────────────────────────────
def extract_biomarkers(text: str) -> list[dict]:
    text_lower = text.lower()
    results = []
    for name, (pattern, low, high) in BIOMARKER_PATTERNS.items():
        m = re.search(pattern, text_lower)
        if m:
            val = float(m.group(1))
            status = "normal" if low <= val <= high else ("high" if val > high else "low")
            results.append({"name": name, "value": val, "status": status,
                             "normal_range": f"{low}–{high}"})
    return results


def detect_disease(text: str, ner_entities: list) -> tuple[str, float]:
    text_lower = text.lower()
    entity_words = " ".join(e["word"].lower() for e in ner_entities)
    combined = text_lower + " " + entity_words

    scores = {}
    for disease, keywords in DISEASE_RULES:
        hits = sum(1 for kw in keywords if kw in combined)
        if hits:
            scores[disease] = hits / len(keywords)

    if not scores:
        return "Unspecified condition", 0.45

    best = max(scores, key=scores.get)
    confidence = min(0.55 + scores[best] * 0.4, 0.97)
    return best.replace("_", " ").title(), round(confidence, 2)


# ── Main entry point ──────────────────────────────────────────────────────────
def analyze_report(text: str) -> dict:
    ner = get_ner_pipeline()

    # Truncate to 512 tokens (BERT limit)
    tokens = text[:2000]
    entities = ner(tokens)

    biomarkers = extract_biomarkers(text)
    disease, confidence = detect_disease(text, entities)

    disease_key = disease.lower().split()[0] if disease else "default"
    medications = MEDICATION_MAP.get(disease_key, MEDICATION_MAP["default"])

    abnormal = [b for b in biomarkers if b["status"] != "normal"]
    flags = [f"{b['name']}: {b['value']} ({b['status'].upper()})" for b in abnormal]

    return {
        "disease": disease,
        "confidence": confidence,
        "biomarkers": biomarkers,
        "abnormal_flags": flags,
        "medications": medications,
        "ner_entities": [{"word": e["word"], "label": e["entity_group"]}
                         for e in entities[:15]],
    }
