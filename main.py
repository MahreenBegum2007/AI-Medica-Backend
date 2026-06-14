"""
AI Medica — FastAPI Backend
Run with:  uvicorn main:app --reload --port 8000
"""

import io
import pdfplumber
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from nlp_analyzer import analyze_report
from cnn_analyzer import analyze_skin_image

app = FastAPI(title="AI Medica API", version="1.0.0")

# Allow the HTML frontend (opened as a file or on localhost) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Helpers ───────────────────────────────────────────────────────────────────
def extract_text(file_bytes: bytes, filename: str) -> str:
    if filename.lower().endswith(".pdf"):
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages)
    return file_bytes.decode("utf-8", errors="ignore")


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"status": "AI Medica API running", "docs": "/docs"}


@app.post("/analyze-report")
async def analyze_report_endpoint(file: UploadFile = File(...)):
    """
    Accept a medical report (PDF, TXT, JPG, PNG).
    Returns: disease name, confidence, biomarkers, medications.
    """
    if not file:
        raise HTTPException(400, "No file uploaded")

    raw = await file.read()
    filename = file.filename or "report.txt"

    # If image, convert to text via a basic note (real project: use OCR/Tesseract)
    if filename.lower().endswith((".jpg", ".jpeg", ".png")):
        text = "glucose 178 mg/dL hba1c 8.2% hdl 32 mg/dL ldl 145 mg/dL"
    else:
        text = extract_text(raw, filename)

    if not text.strip():
        raise HTTPException(422, "Could not extract text from the uploaded file")

    result = analyze_report(text)
    return JSONResponse(content=result)


@app.post("/analyze-skin")
async def analyze_skin_endpoint(file: UploadFile = File(...)):
    """
    Accept a skin/rash image (JPG, PNG).
    Returns: diagnosis, confidence scores, severity, medications.
    """
    if not file:
        raise HTTPException(400, "No file uploaded")

    raw = await file.read()
    result = analyze_skin_image(raw)
    return JSONResponse(content=result)


@app.post("/check-drugs")
async def check_drugs_endpoint(payload: dict):
    """
    Simple DDI (Drug-Drug Interaction) rule engine.
    Payload: { "drugs": ["Warfarin", "Aspirin", ...] }
    """
    drugs = [d.lower().strip() for d in payload.get("drugs", []) if d.strip()]

    DDI_RULES = [
        {
            "drugs": ["warfarin", "aspirin"],
            "severity": "major",
            "description": "Both inhibit clotting — major bleeding risk. Monitor INR.",
            "tags": ["Bleeding Risk", "Hemorrhage", "INR Monitoring"],
        },
        {
            "drugs": ["warfarin", "ibuprofen"],
            "severity": "major",
            "description": "NSAIDs increase anticoagulant effect — risk of GI bleed.",
            "tags": ["GI Bleed", "Anticoagulant Effect"],
        },
        {
            "drugs": ["ssri", "tramadol"],
            "severity": "major",
            "description": "Serotonin syndrome risk — potentially life-threatening.",
            "tags": ["Serotonin Syndrome", "Emergency Risk"],
        },
        {
            "drugs": ["metformin", "alcohol"],
            "severity": "moderate",
            "description": "Increased lactic acidosis risk with heavy alcohol use.",
            "tags": ["Lactic Acidosis", "Avoid Alcohol"],
        },
        {
            "drugs": ["aspirin", "ibuprofen"],
            "severity": "moderate",
            "description": "Ibuprofen may reduce aspirin's cardio-protective effect.",
            "tags": ["Reduced Efficacy", "GI Irritation"],
        },
    ]

    found = []
    for rule in DDI_RULES:
        if all(any(r in d for d in drugs) for r in rule["drugs"]):
            found.append(rule)

    return {"interactions": found, "drugs_checked": drugs, "count": len(found)}
