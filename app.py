import asyncio, json, uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from sync_core import run_sync, run_crop

WORKSPACE = Path(__file__).parent / "workspace"
WORKSPACE.mkdir(exist_ok=True)

app = FastAPI()
_pool = ThreadPoolExecutor(max_workers=4)


def _sse(job_fn: Callable[[Callable], list[str]]) -> StreamingResponse:
    """SSE StreamingResponse로 job_fn 실행. job_fn(cb) 형태."""
    async def stream():
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()

        def cb(msg: str):
            asyncio.run_coroutine_threadsafe(q.put({"log": msg}), loop)

        fut = _pool.submit(job_fn, cb)

        while not fut.done() or not q.empty():
            try:
                ev = await asyncio.wait_for(q.get(), timeout=0.3)
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
            except asyncio.TimeoutError:
                yield ": ping\n\n"

        # future 완료 후 큐에 남은 메시지 처리
        await asyncio.sleep(0.05)
        while not q.empty():
            ev = q.get_nowait()
            yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"

        try:
            files = fut.result()
            yield f"data: {json.dumps({'done': True, 'files': files}, ensure_ascii=False)}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ─── Upload ──────────────────────────────────────────────────────────────────

@app.post("/api/upload")
async def upload(files: list[UploadFile] = File(...)):
    sid = str(uuid.uuid4())
    inp = WORKSPACE / sid / "input"
    inp.mkdir(parents=True)
    saved = []
    for f in files:
        dst = inp / f.filename
        with open(dst, "wb") as out:
            out.write(await f.read())
        saved.append(f.filename)
    return {"session_id": sid, "files": saved}


# ─── Sync (GET + SSE) ─────────────────────────────────────────────────────────

@app.get("/api/sync/{sid}")
async def sync(sid: str):
    d = WORKSPACE / sid
    if not d.exists():
        raise HTTPException(404, "세션을 찾을 수 없습니다")
    return _sse(lambda cb: run_sync(d, cb))


# ─── Crop (POST + SSE) ────────────────────────────────────────────────────────

class CropBody(BaseModel):
    start: float
    end: float


@app.post("/api/crop/{sid}")
async def crop(sid: str, body: CropBody):
    d = WORKSPACE / sid
    if not d.exists():
        raise HTTPException(404, "세션을 찾을 수 없습니다")
    return _sse(lambda cb: run_crop(d, body.start, body.end, cb))


# ─── Video serving (Range 지원) ───────────────────────────────────────────────

@app.get("/api/videos/{sid}/{vtype}/{filename}")
async def serve_video(sid: str, vtype: str, filename: str, request: Request):
    if vtype not in ("synced", "cropped"):
        raise HTTPException(400)
    p = WORKSPACE / sid / vtype / filename
    if not p.exists():
        raise HTTPException(404)

    size = p.stat().st_size
    rng  = request.headers.get("range")

    if rng:
        r0, r1 = rng.replace("bytes=", "").split("-")
        s = int(r0) if r0 else 0
        e = int(r1) if r1 else size - 1
        e = min(e, size - 1)
        n = e - s + 1

        def gen():
            with open(p, "rb") as f:
                f.seek(s)
                left = n
                while left:
                    chunk = f.read(min(65536, left))
                    if not chunk:
                        break
                    left -= len(chunk)
                    yield chunk

        return StreamingResponse(gen(), status_code=206, headers={
            "Content-Range": f"bytes {s}-{e}/{size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(n),
            "Content-Type": "video/mp4",
        })

    return FileResponse(p, media_type="video/mp4",
                        headers={"Accept-Ranges": "bytes"})


# ─── Download ─────────────────────────────────────────────────────────────────

@app.get("/api/download/{sid}/{vtype}/{filename}")
async def download(sid: str, vtype: str, filename: str):
    if vtype not in ("synced", "cropped"):
        raise HTTPException(400)
    p = WORKSPACE / sid / vtype / filename
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="video/mp4", filename=filename,
                        headers={"Content-Disposition": f'attachment; filename="{filename}"'})


# ─── Static (반드시 API 라우트 뒤에 위치) ────────────────────────────────────

app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="static")
