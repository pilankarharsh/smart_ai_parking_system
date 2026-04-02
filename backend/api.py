"""
backend/api.py

FastAPI application exposing:
  GET  /api/snapshot      → current slots + stats + recent events (JSON)
  GET  /api/events        → full event log with filtering
  GET  /api/slots         → slot states only
  GET  /api/stats         → summary statistics
  GET  /video_feed        → MJPEG stream of annotated camera frame
  GET  /                  → serves the React dashboard (index.html)
"""

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Query, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select, desc
from sqlalchemy.ext.asyncio import AsyncSession

from database.models import init_db, get_db, ParkingEvent, SlotState
from backend.detector import ParkingDetector, ParkingState
from config import settings


# ── shared state (detector writes, API reads) ─────────────────────────────────
parking_state = ParkingState()
detector:  Optional[ParkingDetector] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start detector on launch, stop it on shutdown."""
    global detector
    await init_db()

    detector = ParkingDetector(
        camera_source  = settings.CAMERA_SOURCE,
        slots_config   = settings.SLOTS_CONFIG,
        yolo_model     = settings.YOLO_MODEL,
        confidence     = settings.DETECTION_CONFIDENCE,
        process_width  = settings.PROCESS_WIDTH,
        ocr_cooldown   = settings.OCR_COOLDOWN_FRAMES,
        state          = parking_state,
    )
    detector.start()

    yield

    if detector:
        detector.stop()


# ── app setup ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Smart Parking API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# serve React build from /static
STATIC_DIR = Path(__file__).parent.parent / "frontend" / "dist"
if STATIC_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(STATIC_DIR / "assets")), name="assets")


# ── API routes ────────────────────────────────────────────────────────────────

@app.get("/api/snapshot")
async def get_snapshot():
    """One-shot endpoint: slots + stats + last 20 events."""
    return parking_state.get_snapshot()


@app.get("/api/slots")
async def get_slots():
    return {"slots": parking_state.get_snapshot()["slots"]}


@app.get("/api/stats")
async def get_stats():
    return parking_state.get_snapshot()["stats"]


@app.get("/api/events")
async def get_events(
    limit:      int = Query(50, le=200),
    event_type: Optional[str] = Query(None, description="entry | exit"),
    slot_id:    Optional[str] = Query(None),
    plate:      Optional[str] = Query(None),
    db: AsyncSession = Depends(get_db),
):
    """
    Query the persisted event log.
    Falls back to in-memory events if DB is empty (e.g. first run).
    """
    q = select(ParkingEvent).order_by(desc(ParkingEvent.timestamp)).limit(limit)
    if event_type:
        q = q.where(ParkingEvent.event_type == event_type)
    if slot_id:
        q = q.where(ParkingEvent.slot_id == slot_id)
    if plate:
        q = q.where(ParkingEvent.plate.ilike(f"%{plate}%"))

    result = await db.execute(q)
    rows   = result.scalars().all()

    if rows:
        return {
            "events": [
                {
                    "id":         r.id,
                    "track_id":   r.track_id,
                    "slot_id":    r.slot_id,
                    "plate":      r.plate,
                    "ocr_conf":   r.ocr_conf,
                    "event_type": r.event_type,
                    "timestamp":  r.timestamp.isoformat() if r.timestamp else None,
                    "dwell_secs": r.dwell_secs,
                }
                for r in rows
            ]
        }
    # in-memory fallback
    events = parking_state.get_snapshot()["events"]
    if event_type:
        events = [e for e in events if e["event_type"] == event_type]
    return {"events": events[:limit]}


@app.get("/api/health")
async def health():
    return {"status": "ok", "detector_running": detector is not None and detector._running}


# ── MJPEG video stream ────────────────────────────────────────────────────────

async def _frame_generator():
    """Yields MJPEG boundary frames at ~15 fps."""
    while True:
        frame = parking_state.get_frame()
        if frame:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
            )
        await asyncio.sleep(0.067)   # ~15 fps


@app.get("/video_feed")
async def video_feed():
    return StreamingResponse(
        _frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


# ── serve React SPA ───────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
@app.get("/{full_path:path}", response_class=HTMLResponse)
async def serve_spa(full_path: str = ""):
    index = STATIC_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return HTMLResponse("<h2>Dashboard not built yet — run: cd frontend && npm run build</h2>")
