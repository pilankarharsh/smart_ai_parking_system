"""
backend/detector.py

Core vision pipeline:
  VideoCapture → YOLO detection → ByteTrack → slot assignment → EasyOCR

Runs in a background thread. Pushes state updates into a shared
ParkingState object that the FastAPI app reads from.
"""

import cv2
import time
import threading
import numpy as np
from datetime import datetime
from collections import defaultdict
from typing import Optional

import supervision as sv
from ultralytics import YOLO

from utils.ocr import read_plate, crop_from_bbox
from utils.slot_manager import SlotManager


# YOLO class IDs for vehicles (COCO) - Only cars for parking detection
VEHICLE_CLASSES = {2: "car"}  # Only class 2 (car), excluding motorcycles, buses, trucks


class ParkingState:
    """
    Thread-safe shared state between the detector thread and FastAPI.
    FastAPI reads this; detector writes it.
    """

    def __init__(self):
        self._lock          = threading.Lock()
        self.latest_frame   = None          # annotated JPEG bytes
        self.slot_snapshot  = []            # list of slot dicts
        self.events         = []            # last 50 events
        self.stats          = {
            "total": 0, "free": 0, "occupied": 0,
            "avg_dwell_mins": 0, "fps": 0,
        }

    def update_frame(self, jpeg: bytes):
        with self._lock:
            self.latest_frame = jpeg

    def update_slots(self, snapshot: list, free: int, occ: int, total: int, fps: float):
        with self._lock:
            self.slot_snapshot  = snapshot
            self.stats["free"]     = free
            self.stats["occupied"] = occ
            self.stats["total"]    = total
            self.stats["fps"]      = round(fps, 1)

    def push_event(self, event: dict):
        with self._lock:
            self.events.insert(0, event)
            if len(self.events) > 50:
                self.events.pop()

    def update_avg_dwell(self, secs: Optional[int]):
        if secs is None:
            return
        with self._lock:
            exits = [e for e in self.events if e["event_type"] == "exit" and e.get("dwell_secs")]
            if exits:
                avg = sum(e["dwell_secs"] for e in exits) / len(exits)
                self.stats["avg_dwell_mins"] = round(avg / 60, 1)

    def get_frame(self) -> Optional[bytes]:
        with self._lock:
            return self.latest_frame

    def get_snapshot(self) -> dict:
        with self._lock:
            return {
                "slots":  self.slot_snapshot,
                "stats":  self.stats,
                "events": self.events[:20],
            }


class ParkingDetector:
    """
    Runs the full detection pipeline. Call `.start()` to launch the
    background thread; call `.stop()` to shut it down cleanly.
    """

    def __init__(
        self,
        camera_source,
        slots_config: str,
        yolo_model: str = "yolov8s.pt",
        confidence: float = 0.45,
        process_width: int = 1280,
        ocr_cooldown: int = 30,
        state: Optional[ParkingState] = None,
    ):
        self.source         = camera_source
        self.confidence     = confidence
        self.process_width  = process_width
        self.ocr_cooldown   = ocr_cooldown
        self.state          = state or ParkingState()
        self._running       = False
        self._thread        = None

        print("⏳  Loading YOLO model...")
        self.model = YOLO(yolo_model)
        print(f"✓  YOLO loaded: {yolo_model}")

        self.tracker = sv.ByteTrack(
            track_activation_threshold=0.25,
            lost_track_buffer=30,
            minimum_matching_threshold=0.8,
            frame_rate=25,
        )

        self.slots = SlotManager(slots_config)
        self.state.stats["total"] = len(self.slots.slots)

        # per-track metadata
        self._entry_times: dict[int, datetime] = {}
        self._ocr_cooldown: dict[int, int]     = defaultdict(int)  # track_id → frames until next OCR
        self._track_plates: dict[int, str]     = {}

    # ── annotator setup ───────────────────────────────────────────────────────
    def _make_annotators(self):
        self._box_ann   = sv.BoxAnnotator(thickness=2)
        self._label_ann = sv.LabelAnnotator(
            text_scale=0.5, text_thickness=1,
            text_position=sv.Position.TOP_LEFT
        )

    # ── main loop ─────────────────────────────────────────────────────────────
    def _run(self):
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            print(f"❌  Cannot open camera source: {self.source}")
            return

        # try to set resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._make_annotators()

        fps_timer  = time.time()
        fps_frames = 0
        fps        = 0.0

        print("🎥  Detection pipeline started.")

        while self._running:
            ret, frame = cap.read()
            if not ret:
                print("⚠  Frame grab failed — retrying...")
                time.sleep(0.1)
                continue

            # resize for processing
            h, w = frame.shape[:2]
            scale = self.process_width / w
            proc  = cv2.resize(frame, (self.process_width, int(h * scale)))

            # ── YOLO inference ────────────────────────────────────────────────
            results = self.model(
                proc,
                classes=list(VEHICLE_CLASSES.keys()),
                conf=self.confidence,
                verbose=False,
            )[0]

            detections = sv.Detections.from_ultralytics(results)

            # ── ByteTrack ─────────────────────────────────────────────────────
            detections = self.tracker.update_with_detections(detections)

            # ── slot assignment + OCR ─────────────────────────────────────────
            active_track_ids = set()

            for i, track_id in enumerate(detections.tracker_id):
                if track_id is None:
                    continue
                track_id = int(track_id)
                active_track_ids.add(track_id)

                xyxy   = detections.xyxy[i]
                cx     = float((xyxy[0] + xyxy[2]) / 2)
                cy     = float((xyxy[1] + xyxy[3]) / 2)
                slot_id = self.slots.get_slot_for_centroid(cx, cy)

                if slot_id is None:
                    continue

                current_slot = self.slots.get_track_slot(track_id)

                # ── new vehicle entered a slot ─────────────────────────────
                if current_slot is None:
                    self.slots.occupy(slot_id, track_id)
                    self._entry_times[track_id] = datetime.utcnow()
                    self._ocr_cooldown[track_id] = 0

                    event = {
                        "track_id":   track_id,
                        "slot_id":    slot_id,
                        "plate":      None,
                        "ocr_conf":   None,
                        "event_type": "entry",
                        "timestamp":  datetime.utcnow().isoformat(),
                        "dwell_secs": None,
                    }
                    self.state.push_event(event)
                    print(f"🚗  Entry  track={track_id}  slot={slot_id}")

                # ── OCR (throttled) ────────────────────────────────────────
                if self._ocr_cooldown[track_id] <= 0 and track_id not in self._track_plates:
                    crop = crop_from_bbox(proc, xyxy)
                    plate, conf = read_plate(crop)
                    if plate:
                        self._track_plates[track_id] = plate
                        self.slots.update_plate(slot_id or current_slot, plate)
                        print(f"🔤  OCR   track={track_id}  plate={plate}  conf={conf:.2f}")
                        # back-patch the entry event with the plate
                        with self.state._lock:
                            for ev in self.state.events:
                                if ev["track_id"] == track_id and ev["event_type"] == "entry":
                                    ev["plate"]    = plate
                                    ev["ocr_conf"] = conf
                                    break
                    self._ocr_cooldown[track_id] = self.ocr_cooldown
                else:
                    self._ocr_cooldown[track_id] -= 1

            # ── handle exits (tracks that disappeared) ────────────────────────
            all_slot_track_ids = {
                s.track_id for s in self.slots.slots.values() if s.track_id is not None
            }
            for tid in all_slot_track_ids - active_track_ids:
                slot_id = self.slots.get_track_slot(tid)
                if slot_id is None:
                    continue
                entry_time = self._entry_times.pop(tid, None)
                dwell = int((datetime.utcnow() - entry_time).total_seconds()) if entry_time else None
                plate = self._track_plates.pop(tid, None)
                self.slots.free(slot_id)
                event = {
                    "track_id":   tid,
                    "slot_id":    slot_id,
                    "plate":      plate,
                    "ocr_conf":   None,
                    "event_type": "exit",
                    "timestamp":  datetime.utcnow().isoformat(),
                    "dwell_secs": dwell,
                }
                self.state.push_event(event)
                self.state.update_avg_dwell(dwell)
                dwell_str = f"{dwell//60}m {dwell%60}s" if dwell else "?"
                print(f"🏁  Exit   track={tid}  slot={slot_id}  dwell={dwell_str}")

            # ── update shared state ───────────────────────────────────────────
            self.state.update_slots(
                self.slots.snapshot(),
                self.slots.free_count,
                self.slots.occupied_count,
                len(self.slots.slots),
                fps,
            )

            # ── annotate frame ────────────────────────────────────────────────
            annotated = self._annotate(proc, detections)

            # JPEG encode and push
            _, jpg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 75])
            self.state.update_frame(jpg.tobytes())

            # FPS counter
            fps_frames += 1
            elapsed = time.time() - fps_timer
            if elapsed >= 1.0:
                fps        = fps_frames / elapsed
                fps_frames = 0
                fps_timer  = time.time()

        cap.release()
        print("🛑  Detector stopped.")

    def _annotate(self, frame: np.ndarray, detections: sv.Detections) -> np.ndarray:
        """Draw slot overlays + detection boxes on frame."""
        out = frame.copy()

        # draw slot polygons
        for slot in self.slots.slots.values():
            pts   = np.array(list(slot.polygon.exterior.coords[:-1]), dtype=np.int32)
            color = (0, 200, 80) if slot.status == "free" else (0, 60, 220)
            overlay = out.copy()
            cv2.fillPoly(overlay, [pts], color)
            cv2.addWeighted(overlay, 0.25, out, 0.75, 0, out)
            cv2.polylines(out, [pts], True, color, 2)
            cx = int(np.mean(pts[:, 0]))
            cy = int(np.mean(pts[:, 1]))
            label = f"{slot.id}"
            if slot.plate:
                label += f" {slot.plate}"
            cv2.putText(out, label, (cx - 20, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        # draw detection boxes
        if len(detections) > 0:
            labels = [
                f"T{int(tid)} {VEHICLE_CLASSES.get(int(cls), 'vehicle')}"
                for tid, cls in zip(
                    detections.tracker_id or [],
                    detections.class_id   or [],
                )
            ]
            out = self._box_ann.annotate(out, detections)
            out = self._label_ann.annotate(out, detections, labels=labels)

        # FPS overlay
        fps_val = self.state.stats.get("fps", 0)
        cv2.putText(out, f"FPS: {fps_val:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        return out

    # ── lifecycle ─────────────────────────────────────────────────────────────
    def start(self):
        self._running = True
        self._thread  = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
