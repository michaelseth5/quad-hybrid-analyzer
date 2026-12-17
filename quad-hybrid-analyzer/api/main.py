"""FastAPI inference endpoint for the QUAD Hybrid Analyzer.

    QUAD_ARTIFACTS=artifacts uvicorn api.main:app --port 8000

POST /analyze        JSON {"text": "...", "title": "..."}
POST /analyze/file   multipart upload (.pdf, .docx, .txt)
GET  /health         model + routing status
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from quad_hybrid.engine import HybridAnalyzer
from quad_hybrid.extract import extract_text, normalize_text

MAX_BYTES = 20 * 1024 * 1024
MAX_CHARS = 2_000_000

app = FastAPI(title="QUAD Hybrid Analyzer", version="0.1.0",
              description="Clause detection and risk triage for commercial contracts. Supports human review; not legal advice.")


@lru_cache(maxsize=1)
def analyzer() -> HybridAnalyzer:
    return HybridAnalyzer.from_dir(os.environ.get("QUAD_ARTIFACTS", "artifacts"),
                                   load_transformer=os.environ.get("QUAD_LOAD_TRANSFORMER", "1") == "1")


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=20, max_length=MAX_CHARS)
    title: str | None = None
    top_passages: int = Field(2, ge=1, le=5)


class Evidence(BaseModel):
    passage_index: int
    char_start: int
    char_end: int
    sentence: str
    selection: str
    top_terms: list[str]


class Clause(BaseModel):
    status: Literal["present", "possible", "not_detected", "not_detected_unreliable"]
    probability: float
    threshold: float
    model: str
    routed_model: str
    reliability: dict
    evidence: list[Evidence]


class RiskDriver(BaseModel):
    category: str
    score: int
    level: str
    status: str
    reasons: list[str]


class Risk(BaseModel):
    score: int
    level: Literal["Low", "Medium", "High"]
    drivers: list[RiskDriver]
    review_flags: list[str]


class Report(BaseModel):
    title: str | None
    contract_type: str
    n_passages: int
    risk: Risk
    summary: dict[str, list[str]]
    clauses: dict[str, Clause]
    models_used: list[str]
    fallbacks: dict[str, str]
    disclaimer: str


@app.get("/health")
def health():
    a = analyzer()
    return {"status": "ok", "transformer_loaded": a.transformer is not None, "rare_detector_loaded": a.rare is not None,
            "routes": {m: sum(v == m for v in a.routes.values()) for m in set(a.routes.values())}}


@app.post("/analyze", response_model=Report)
def analyze(req: AnalyzeRequest):
    try:
        return analyzer().analyze(normalize_text(req.text), req.title, req.top_passages)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/analyze/file", response_model=Report)
async def analyze_file(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "file too large (20 MB max)")
    try:
        text = extract_text(data, file.filename or "upload.txt")
        if len(text) > MAX_CHARS:
            raise ValueError("document too long")
        return analyzer().analyze(text, file.filename)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
