import asyncio
import gc
from typing import Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, Query, Body
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# import your code without modifying it
from med7_extractor import extract_drugs_and_doses_from_pdf

# optional torch cleanup for GPU memory
try:
    import torch
except Exception:
    torch = None

app = FastAPI(title="med7 PDF NER API (on demand)", version="1.0.0")

# prevent concurrent loads if GPU is tight
SINGLE_LOAD = asyncio.Semaphore(1)

class ExtractResponse(BaseModel):
    drugs: list[str]
    doses: list[str]

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/extract", response_model=ExtractResponse)
async def extract_from_pdf(
    text: str = Body(..., embed=True),
    model_name: str = Query("en_core_med7_trf"),
    prefer_gpu: bool = Query(True),
    max_chunk_chars: int = Query(20000, ge=1000, le=200000),
    max_ner_chars_per_chunk: int = Query(30000, ge=2000, le=200000),
):
    if not text:
        raise HTTPException(status_code=400, detail="Please provide text")

    async with SINGLE_LOAD:
        try:
            result = extract_drugs_and_doses_from_pdf(
                text,
                model_name=model_name,
                prefer_gpu=prefer_gpu,
                max_chunk_chars=max_chunk_chars,
                max_ner_chars_per_chunk=max_ner_chars_per_chunk,
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Extraction failed: {e}")
        finally:
            # force memory reclamation after your function already called gc.collect()
            if torch is not None and hasattr(torch, "cuda") and torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            gc.collect()

    return JSONResponse(result)
