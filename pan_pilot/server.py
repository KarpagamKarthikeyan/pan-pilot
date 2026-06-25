"""FastAPI app: live UI, MJPEG stream, state polling endpoints."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from starlette.requests import Request

from pan_pilot import config
from pan_pilot.orchestrator import Orchestrator
from pan_pilot.recipe import Recipe

logger = logging.getLogger(__name__)

app = FastAPI(title="pan-pilot")
templates = Jinja2Templates(directory=str(config.TEMPLATES_DIR))
orch = Orchestrator()


def _list_recipes() -> list[dict]:
    return [
        {"file": p.name, "name": Recipe.from_yaml(p).name}
        for p in sorted(config.RECIPES_DIR.glob("*.yaml"))
    ]


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        request,
        "index.html",
        {"recipes": _list_recipes()},
    )


@app.get("/api/state")
async def api_state() -> dict:
    return orch.snapshot()


@app.post("/api/start")
async def api_start(recipe_file: str) -> dict:
    path = config.RECIPES_DIR / recipe_file
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"recipe not found: {recipe_file}")
    recipe = Recipe.from_yaml(path)
    orch.start(recipe)
    return orch.snapshot()


@app.post("/api/stop")
async def api_stop() -> dict:
    orch.stop()
    return orch.snapshot()


@app.get("/api/frame")
async def api_frame() -> Response:
    jpeg = orch.latest_jpeg()
    if jpeg is None:
        raise HTTPException(status_code=404, detail="no frame available yet")
    return Response(content=jpeg, media_type="image/jpeg")


async def _mjpeg_stream() -> AsyncIterator[bytes]:
    boundary = b"--frame"
    while True:
        jpeg = orch.latest_jpeg()
        if jpeg is not None:
            yield boundary + b"\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n"
        await asyncio.sleep(0.1)


@app.get("/api/stream")
async def api_stream() -> StreamingResponse:
    return StreamingResponse(_mjpeg_stream(), media_type="multipart/x-mixed-replace; boundary=frame")
