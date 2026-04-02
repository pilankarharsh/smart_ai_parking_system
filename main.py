"""
main.py — entry point for Smart Parking System

Usage:
    python main.py
"""
import uvicorn
from config import settings

if __name__ == "__main__":
    print(f"""
╔══════════════════════════════════════════════╗
║        Smart AI Parking System v1.0          ║
║   YOLO v8 + ByteTrack + EasyOCR              ║
╚══════════════════════════════════════════════╝

  API + Dashboard → http://localhost:{settings.API_PORT}
  Video feed      → http://localhost:{settings.API_PORT}/video_feed
  API docs        → http://localhost:{settings.API_PORT}/docs

  Camera source : {settings.CAMERA_SOURCE}
  YOLO model    : {settings.YOLO_MODEL}
  Slots config  : {settings.SLOTS_CONFIG}
  Process width : {settings.PROCESS_WIDTH}px
""")
    uvicorn.run(
        "backend.api:app",
        host    = settings.API_HOST,
        port    = settings.API_PORT,
        reload  = False,
        workers = 1,
    )
