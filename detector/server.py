"""Local web UI and JSON API on 127.0.0.1:8000.

    python -m detector.server --bundle bundle
    AIDETECTOR_BUNDLE=bundle uvicorn detector.server:app

POST /api/analyze {"text": ..., "profile": null | "default" | "school_essay", "explain": false, "sentences": true}
An unknown profile gives HTTP 400; any other error HTTP 500 with a JSON body.
"""
import argparse
import os
import threading

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from .api import AIDetector

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
_lock = threading.Lock()
_det = {}


def detector():
    if "det" not in _det:
        _det["det"] = AIDetector(os.environ.get("AIDETECTOR_BUNDLE", "bundle"))
    return _det["det"]


class Request(BaseModel):
    text: str
    profile: str | None = None
    explain: bool = False
    sentences: bool = True


app = FastAPI(title="aidetect")


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC, "index.html"))


@app.get("/api/info")
def info():
    try:
        with _lock:
            det = detector()
            return det.model_info()
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=500)


@app.post("/api/analyze")
def analyze(req: Request):
    try:
        with _lock:
            det = detector()
            return det.analyze(req.text, sentences=req.sentences, explain=req.explain, profile=req.profile)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=500)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=os.environ.get("AIDETECTOR_BUNDLE", "bundle"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    os.environ["AIDETECTOR_BUNDLE"] = args.bundle
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
