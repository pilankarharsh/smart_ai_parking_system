"""
calibration/calibrate_slots.py

Interactive tool to define parking slot polygons on a still frame.
Run this ONCE before starting the main system.

Usage:
    python calibration/calibrate_slots.py --image path/to/frame.jpg
    python calibration/calibrate_slots.py --camera 0   # captures a frame live

Controls:
    Left click      : add a point to current polygon
    Right click     : undo last point
    ENTER           : finish current slot polygon
    D               : delete last completed slot
    S               : save and exit
    ESC             : exit without saving
    R               : reset all slots
"""

import cv2
import json
import argparse
import numpy as np
from pathlib import Path


# ── colour palette for slots ─────────────────────────────────────────────────
COLOURS = [
    (52, 211, 153), (251, 191,  36), ( 96, 165, 250), (248, 113, 113),
    (167, 139, 250), (251, 146,  60), ( 34, 211, 238), (244, 114, 182),
    (163, 230,  53), (232, 121,   0),
]


class SlotCalibrator:
    def __init__(self, image: np.ndarray):
        self.orig       = image.copy()
        self.frame      = image.copy()
        self.slots: list[dict] = []          # completed slots
        self.current_pts: list[tuple] = []   # points for slot being drawn
        self.window     = "Slot Calibrator"

        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window, 1280, 720)
        cv2.setMouseCallback(self.window, self._mouse_cb)

    # ── mouse handler ─────────────────────────────────────────────────────────
    def _mouse_cb(self, event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.current_pts.append((x, y))
            self._redraw()
        elif event == cv2.EVENT_RBUTTONDOWN:
            if self.current_pts:
                self.current_pts.pop()
                self._redraw()
        elif event == cv2.EVENT_MOUSEMOVE:
            self._redraw(cursor=(x, y))

    # ── drawing ───────────────────────────────────────────────────────────────
    def _redraw(self, cursor=None):
        self.frame = self.orig.copy()

        # draw completed slots
        for i, slot in enumerate(self.slots):
            pts   = np.array(slot["polygon"], dtype=np.int32)
            color = COLOURS[i % len(COLOURS)]
            overlay = self.frame.copy()
            cv2.fillPoly(overlay, [pts], color)
            cv2.addWeighted(overlay, 0.25, self.frame, 0.75, 0, self.frame)
            cv2.polylines(self.frame, [pts], True, color, 2)
            cx = int(np.mean(pts[:, 0]))
            cy = int(np.mean(pts[:, 1]))
            cv2.putText(self.frame, slot["id"], (cx - 14, cy + 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        # draw in-progress polygon
        if self.current_pts:
            color = COLOURS[len(self.slots) % len(COLOURS)]
            for pt in self.current_pts:
                cv2.circle(self.frame, pt, 5, color, -1)
            if len(self.current_pts) > 1:
                pts = np.array(self.current_pts, dtype=np.int32)
                cv2.polylines(self.frame, [pts], False, color, 2)
            # live edge to cursor
            if cursor:
                cv2.line(self.frame, self.current_pts[-1], cursor, color, 1)

        # HUD
        self._draw_hud()
        cv2.imshow(self.window, self.frame)

    def _draw_hud(self):
        lines = [
            f"Slots defined: {len(self.slots)}",
            f"Drawing slot: P{len(self.slots)+1}  ({len(self.current_pts)} pts)",
            "LClick=add pt  RClick=undo  ENTER=finish slot",
            "D=delete last  S=save  ESC=quit  R=reset",
        ]
        for i, line in enumerate(lines):
            y = 24 + i * 22
            cv2.rectangle(self.frame, (8, y - 16), (8 + len(line) * 9, y + 6),
                          (0, 0, 0), -1)
            cv2.putText(self.frame, line, (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)

    # ── actions ───────────────────────────────────────────────────────────────
    def _finish_slot(self):
        if len(self.current_pts) < 3:
            print("⚠  Need at least 3 points to define a slot.")
            return
        slot_id = f"P{len(self.slots)+1}"
        self.slots.append({"id": slot_id, "polygon": self.current_pts.copy()})
        print(f"✓  Slot {slot_id} saved with {len(self.current_pts)} points.")
        self.current_pts = []
        self._redraw()

    def _delete_last(self):
        if self.slots:
            removed = self.slots.pop()
            print(f"✗  Deleted slot {removed['id']}.")
            self._redraw()

    # ── main loop ─────────────────────────────────────────────────────────────
    def run(self) -> list[dict] | None:
        print("\n🅿  Smart Parking — Slot Calibrator")
        print("   Draw polygons around each parking slot.\n")
        self._redraw()

        while True:
            key = cv2.waitKey(20) & 0xFF
            if key == 13:                  # ENTER
                self._finish_slot()
            elif key == ord('d'):
                self._delete_last()
            elif key == ord('r'):
                self.slots = []
                self.current_pts = []
                print("↺  All slots cleared.")
                self._redraw()
            elif key == ord('s'):
                cv2.destroyAllWindows()
                return self.slots
            elif key == 27:                # ESC
                cv2.destroyAllWindows()
                return None

        return None


# ── entry point ───────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Parking slot calibration tool")
    group  = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image",  type=str, help="Path to a still image of the parking lot")
    group.add_argument("--camera", type=int, default=None, help="Camera index to grab a live frame")
    parser.add_argument("--output", type=str, default="slots_config.json",
                        help="Output JSON file (default: slots_config.json)")
    args = parser.parse_args()

    # load image
    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            print(f"❌  Cannot read image: {args.image}")
            return
    else:
        cap = cv2.VideoCapture(args.camera)
        ret, img = cap.read()
        cap.release()
        if not ret:
            print(f"❌  Cannot capture from camera {args.camera}")
            return
        print(f"📷  Captured frame from camera {args.camera}")

    calibrator = SlotCalibrator(img)
    slots      = calibrator.run()

    if slots is None:
        print("⚠  Calibration cancelled — nothing saved.")
        return

    if not slots:
        print("⚠  No slots defined — nothing saved.")
        return

    config = {
        "version": 1,
        "image_size": [img.shape[1], img.shape[0]],  # [width, height]
        "slots": slots,
    }

    out_path = Path(args.output)
    out_path.write_text(json.dumps(config, indent=2))
    print(f"\n✅  Saved {len(slots)} slots → {out_path.resolve()}")
    print("   Copy this file to the project root before running the main system.")


if __name__ == "__main__":
    main()
