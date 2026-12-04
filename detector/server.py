"""Local web UI and JSON API on 127.0.0.1:8642.

    python -m detector.server --bundle bundle [--preload]
    AIDETECTOR_BUNDLE=bundle uvicorn detector.server:app

POST /api/analyze {"text": ..., "profile": null | "default" | "school_essay", "explain": false, "sentences": true}
An unknown profile gives HTTP 400, a text over AIDETECTOR_MAX_CHARS characters (default 60,000) HTTP 413, any other
error HTTP 500 with a JSON body.

Remote use (docs/REMOTE.md): the server stays on 127.0.0.1 and Tailscale Serve proxies to it. Tailscale Serve adds
the Tailscale-User-Login header of the tailnet user making the request (and drops any copy the client sent). When
AIDETECTOR_TAILSCALE_USERS is set (comma-separated logins), only requests carrying an allowed login are served
(Tailscale Serve connects from 127.0.0.1, so "local" proves nothing; use the Tailscale address or the CLI on the PC
too); requests through Tailscale Funnel (the public internet) are always refused.
"""
import argparse
import os
import threading

from fastapi import FastAPI, Request as HTTPRequest
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from .api import AIDetector

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
_lock = threading.Lock()
_det = {}


def max_chars():
    return int(os.environ.get("AIDETECTOR_MAX_CHARS", "60000"))


def allowed_users():
    return {u.strip().lower() for u in os.environ.get("AIDETECTOR_TAILSCALE_USERS", "").split(",") if u.strip()}


def detector():
    if "det" not in _det:
        _det["det"] = AIDetector(os.environ.get("AIDETECTOR_BUNDLE", "bundle"))
    return _det["det"]


class Request(BaseModel):
    text: str
    profile: str | None = None
    explain: bool = False
    sentences: bool = True


app = FastAPI(title="aidetect", docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def access(request: HTTPRequest, call_next):
    if request.headers.get("tailscale-funnel-request"):
        return JSONResponse({"error": "not available from the public internet"}, status_code=403)
    users = allowed_users()
    if users:
        login = request.headers.get("tailscale-user-login")
        if login is None or login.lower() not in users:
            return JSONResponse({"error": "not allowed: open the detector through your Tailscale address"},
                                status_code=403)
    return await call_next(request)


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
    if len(req.text) > max_chars():
        return JSONResponse({"error": f"text longer than {max_chars()} characters"}, status_code=413)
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
    ap.add_argument("--port", type=int, default=8642)
    ap.add_argument("--preload", action="store_true", help="load the models at start, not on the first request")
    args = ap.parse_args()
    os.environ["AIDETECTOR_BUNDLE"] = args.bundle
    if args.preload:
        detector()
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
