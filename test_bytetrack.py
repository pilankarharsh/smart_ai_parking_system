#!/usr/bin/env python3
"""
test_bytetrack.py - Test ByteTrack vehicle tracking
"""

import cv2
import numpy as np
from ultralytics import YOLO
import supervision as sv
from utils.slot_manager import SlotManager
from utils.ocr import read_plate

def test_bytetrack():
    """Test ByteTrack vehicle tracking system"""
    print("🔍 TESTING BYTE TRACK VEHICLE TRACKING")
    print("=" * 70)
    
    # Load test image
    image_path = 'test_img.jpg'
    if not os.path.exists(image_path):
        print("❌ test_img.jpg not found")
        return
    
    image = cv2.imread(image_path)
    if image is None:
        print("❌ Could not load test image")
        return
    
    print(f"📷 Loaded image: {image.shape}")
    
    # Load YOLO model
    print("🔍 Loading YOLO model...")
    model = YOLO('yolov8s.pt')
    
    # Initialize ByteTrack
    print("🎯 Initializing ByteTrack...")
    tracker = sv.ByteTrack()
    
    # Load slots
    print("🅿️  Loading slots...")
    slots = SlotManager('slots_config.json')
    
    # Run detection
    print("🎯 Running detection...")
    results = model(image, conf=0.6)
    
    # Get detections
    detections = sv.Detections.from_ultralytics(results[0])
    
    print(f"📊 Raw detections: {len(detections)}")
    
    # Filter for cars only (class 2)
    car_mask = detections.class_id == 2
    detections = detections[car_mask]
    
    print(f"🚗 Car detections: {len(detections)}")
    
    # Apply ByteTrack
    print("📊 Applying ByteTrack...")
    tracked_detections = tracker.update_with_detections(detections)
    
    print(f"🎯 Tracked detections: {len(tracked_detections)}")
    
    # Process each tracked detection
    tracked_vehicles = []
    
    for i, (bbox, conf, class_id, tracker_id) in enumerate(zip(
        tracked_detections.xyxy,
        tracked_detections.confidence,
        tracked_detections.class_id,
        tracked_detections.tracker_id
    )):
        # Calculate centroid
        x1, y1, x2, y2 = bbox
        cx = float((x1 + x2) / 2)
        cy = float((y1 + y2) / 2)
        
        # Get slot assignment
        slot_id = slots.get_slot_for_centroid(cx, cy)
        
        # Crop vehicle
        crop = image[int(y1):int(y2), int(x1):int(x2)]
        
        # Test OCR with slot information
        plate_result, plate_conf = read_plate(crop, slot_id)
        
        tracked_vehicles.append({
            'tracker_id': int(tracker_id) if tracker_id is not None else None,
            'bbox': [int(x1), int(y1), int(x2), int(y2)],
            'conf': float(conf),
            'centroid': (cx, cy),
            'slot': slot_id,
            'plate': plate_result,
            'plate_conf': plate_conf
        })
        
        print(f"\n🚗 Tracked Vehicle {i+1}:")
        print(f"  Tracker ID: {int(tracker_id) if tracker_id is not None else 'None'}")
        print(f"  BBOX: {[int(x1), int(y1), int(x2), int(y2)]}")
        print(f"  Conf: {float(conf):.3f}")
        print(f"  Centroid: ({cx:.1f}, {cy:.1f})")
        print(f"  Slot: {slot_id}")
        print(f"  Plate: {plate_result if plate_result else 'None'}")
        print(f"  Plate Conf: {plate_conf if plate_result else 'N/A'}")
    
    # Create annotated image
    annotated_image = image.copy()
    
    # Draw parking slots
    for slot_id, slot in slots.slots.items():
        polygon = np.array(list(slot.polygon.exterior.coords), np.int32)
        color = (0, 255, 0) if slot_id == 'P1' else (255, 255, 0)
        cv2.polylines(annotated_image, [polygon], True, color, 2)
        cv2.putText(annotated_image, slot_id, tuple(polygon[0]), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    
    # Draw detections and tracking info
    for vehicle in tracked_vehicles:
        x1, y1, x2, y2 = vehicle['bbox']
        tracker_id = vehicle['tracker_id']
        slot = vehicle['slot']
        plate = vehicle['plate']
        
        # Draw bounding box
        color = (0, 255, 0) if slot == 'P2' else (255, 0, 0)
        cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, 2)
        
        # Draw tracker ID
        if tracker_id is not None:
            cv2.putText(annotated_image, f"ID:{tracker_id}", (x1, y1-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Draw slot info
        cv2.putText(annotated_image, f"Slot:{slot}", (x1, y2+20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Draw plate info
        if plate:
            cv2.putText(annotated_image, f"Plate:{plate}", (x1, y2+40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    # Save annotated image
    cv2.imwrite('bytetrack_test_result.jpg', annotated_image)
    print(f"\n💾 Annotated image saved: bytetrack_test_result.jpg")
    
    # Summary
    print(f"\n📊 BYTE TRACK SUMMARY:")
    print(f"  Total detections: {len(tracked_vehicles)}")
    print(f"  Tracked vehicles: {len([v for v in tracked_vehicles if v['tracker_id'] is not None])}")
    print(f"  Plates detected: {len([v for v in tracked_vehicles if v['plate']])}")
    print(f"  Perfect matches: {len([v for v in tracked_vehicles if v['slot'] == 'P2' and v['plate'] == 'GA03W8630'])}")
    
    return tracked_vehicles

if __name__ == "__main__":
    import os
    test_bytetrack()
