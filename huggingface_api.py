"""
HuggingFace Inference API helpers.
Use these when you don't want to run models locally
(no GPU / quick deployment).

Set your token in .env:
  HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxx
"""

import os
import httpx
import base64
from dotenv import load_dotenv

load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN", "")
HF_BASE = "https://api-inference.huggingface.co/models"

HEADERS = {"Authorization": f"Bearer {HF_TOKEN}"}


async def hf_ner(text: str, model="samrawal/bert-base-uncased_clinical-ner") -> list:
    """Run clinical NER via HuggingFace Inference API."""
    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.post(f"{HF_BASE}/{model}",
                              headers=HEADERS, json={"inputs": text[:512]})
        r.raise_for_status()
        return r.json()


async def hf_skin_classify(image_bytes: bytes,
                            model="Anwarkh1/Skin_Disease-Image_Classification") -> list:
    """Classify skin image via HuggingFace Inference API."""
    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.post(f"{HF_BASE}/{model}",
                              headers={**HEADERS, "Content-Type": "application/octet-stream"},
                              content=image_bytes)
        r.raise_for_status()
        return r.json()


async def hf_zero_shot(text: str, labels: list,
                       model="facebook/bart-large-mnli") -> dict:
    """Zero-shot classification — useful for symptom → disease mapping."""
    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.post(
            f"{HF_BASE}/{model}",
            headers=HEADERS,
            json={"inputs": text, "parameters": {"candidate_labels": labels}},
        )
        r.raise_for_status()
        return r.json()
