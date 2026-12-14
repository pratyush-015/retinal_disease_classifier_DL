"""Run with: uvicorn app:app --host 0.0.0.0 --port 7860"""

import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from retina.common import ROOT
from retina.inference import MAX_BYTES, Predictor


@asynccontextmanager
async def lifespan(app):
    app.state.predictor = Predictor()
    app.state.metrics = json.loads((ROOT / "results/metrics.json").read_text())
    yield


app = FastAPI(
    title="Retinal OCT Classifier",
    version="1.0.0",
    lifespan=lifespan,
    description="Four-class educational OCT benchmark demo. Use de-identified research images.",
)


@app.get("/health")
def health():
    return {"status": "ready", "runtime": "ONNX Runtime CPU"}


@app.get("/api/benchmark")
def benchmark(request: Request):
    return request.app.state.metrics


@app.post(
    "/api/predict",
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                kind: {"schema": {"type": "string", "format": "binary"}}
                for kind in ("image/png", "image/jpeg")
            },
        }
    },
)
async def predict(request: Request, response: Response):
    if request.headers.get("content-type", "").split(";", 1)[0] not in {
        "image/png",
        "image/jpeg",
    }:
        raise HTTPException(415, "Send raw PNG or JPEG bytes.")
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_BYTES:
            raise HTTPException(413, "Use a file smaller than 8 MiB.")
        data.extend(chunk)
    try:
        result = await run_in_threadpool(
            request.app.state.predictor.predict, bytes(data)
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    response.headers["Cache-Control"] = "no-store"
    return result


app.mount("/", StaticFiles(directory=ROOT / "docs", html=True), name="web")
