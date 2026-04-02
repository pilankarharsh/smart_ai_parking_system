#!/usr/bin/env python3
"""
test_ocr.py - Test license plate OCR detection on detected vehicles

Usage:
    python test_ocr.py --image test_img.jpg --conf 0.6 --save
"""

import argparse
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import supervision as sv
import json
from shapely.geometry import Point, Polygon

# Vehicle classes from COCO dataset - Only cars for parking detection
VEHICLE_CLASSES = {2: "car"}  # Only class 2 (car), excluding motorcycles, buses, trucks

# Import OCR functions
from utils.ocr import read_plate, crop_from_bbox

def main():
    parser = argparse.ArgumentParser(description="Test license plate OCR detection")
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--conf", type=float, default=0.6, help="Confidence threshold")
    parser.add_argument("--save", action="store_true", help="Save the annotated image")
    parser.add_argument("--model", default="yolov8s.pt", help="YOLO model path")
    parser.add_argument("--slots", help="Path to slots config JSON file for slot assignment testing")
    
    args = parser.parse_args()
    
    # Check if image exists
    image_path = Path(args.image)
    if not image_path.exists():
        print(f"❌ Image not found: {image_path}")
        return
    
    print(f"🔍 Loading YOLO model: {args.model}")
    model = YOLO(args.model)
    
    print(f"📷 Loading image: {image_path}")
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"❌ Failed to load image: {image_path}")
        return
    
    # Load slots configuration if provided
    slots_data = None
    if args.slots:
        slots_path = Path(args.slots)
        if slots_path.exists():
            with open(slots_path, 'r') as f:
                slots_config = json.load(f)
                # Convert to expected format: {slot_id: {polygon: [...]}}
                slots_data = {}
                if 'slots' in slots_config:
                    for slot in slots_config['slots']:
                        slots_data[slot['id']] = {'polygon': slot['polygon']}
                else:
                    slots_data = slots_config
            print(f"🅿️  Loaded {len(slots_data)} parking slots from {slots_path}")
        else:
            print(f"⚠️  Slots file not found: {slots_path}")
    
    print(f"🎯 Running detection with confidence threshold: {args.conf}")
    results = model(
        image,
        classes=list(VEHICLE_CLASSES.keys()),
        conf=args.conf,
        verbose=True,
    )[0]
    
    detections = sv.Detections.from_ultralytics(results)
    
    print(f"\n📊 Detection Results:")
    print(f"   Total detections: {len(detections)}")
    
    if len(detections) > 0:
        # Test slot assignment if slots are loaded
        assigned_slots = {}
        if slots_data:
            print(f"\n🅿️  Slot Assignment Results:")
            
            for i, (class_id, confidence, bbox) in enumerate(zip(detections.class_id, detections.confidence, detections.xyxy)):
                vehicle_type = VEHICLE_CLASSES.get(int(class_id), 'vehicle')
                x1, y1, x2, y2 = bbox
                cx = float((x1 + x2) / 2)
                cy = float((y1 + y2) / 2)
                point = Point(cx, cy)
                
                print(f"   Detection {i+1}: {vehicle_type} centroid at ({cx:.1f}, {cy:.1f})")
                
                assigned_slot = None
                for slot_id, slot_info in slots_data.items():
                    polygon = Polygon(slot_info['polygon'])
                    if point.within(polygon):
                        assigned_slot = slot_id
                        break
                
                if assigned_slot:
                    assigned_slots[i] = assigned_slot
                    print(f"   → Assigned to Slot {assigned_slot}")
                else:
                    print(f"   → No slot assigned")
        
        # OCR Testing
        print(f"\n🔤 OCR License Plate Results:")
        ocr_results = {}
        
        for i, (class_id, confidence, bbox) in enumerate(zip(detections.class_id, detections.confidence, detections.xyxy)):
            vehicle_type = VEHICLE_CLASSES.get(int(class_id), 'vehicle')
            print(f"\n   Detection {i+1}: {vehicle_type}")
            
            # Crop the vehicle bounding box
            crop = crop_from_bbox(image, bbox)
            
            # Run OCR
            plate_text, plate_conf = read_plate(crop)
            
            if plate_text:
                ocr_results[i] = {
                    'plate': plate_text,
                    'confidence': plate_conf
                }
                print(f"   🪖 License Plate: {plate_text} (conf: {plate_conf:.2f})")
            else:
                print(f"   ❌ No license plate detected")
        
        # Create annotators
        box_annotator = sv.BoxAnnotator(thickness=2)
        label_annotator = sv.LabelAnnotator(
            text_scale=0.5, text_thickness=1,
            text_position=sv.Position.TOP_LEFT
        )
        
        # Create labels
        labels = []
        for i, (class_id, confidence) in enumerate(zip(detections.class_id, detections.confidence)):
            vehicle_type = VEHICLE_CLASSES.get(int(class_id), 'vehicle')
            label = f"{vehicle_type} {confidence:.2f}"
            
            # Add slot info
            if slots_data and i in assigned_slots:
                label += f" → {assigned_slots[i]}"
            
            # Add OCR info
            if i in ocr_results:
                label += f" | {ocr_results[i]['plate']}"
            
            labels.append(label)
        
        # Draw slots if available
        annotated_image = image.copy()
        if slots_data:
            for slot_id, slot_info in slots_data.items():
                pts = np.array(slot_info['polygon'], dtype=np.int32)
                cv2.polylines(annotated_image, [pts], True, (0, 255, 0), 2)
                # Add slot ID label
                cx = int(np.mean(pts[:, 0]))
                cy = int(np.mean(pts[:, 1]))
                cv2.putText(annotated_image, slot_id, (cx-15, cy),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Draw centroids for debugging
        for i, bbox in enumerate(detections.xyxy):
            x1, y1, x2, y2 = bbox
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            cv2.circle(annotated_image, (cx, cy), 5, (0, 0, 255), -1)
            cv2.putText(annotated_image, f"C{i+1}", (cx+10, cy),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        
        # Annotate detections
        annotated_image = box_annotator.annotate(annotated_image, detections)
        annotated_image = label_annotator.annotate(annotated_image, detections, labels=labels)
        
        # Print detection details
        print(f"\n📋 Summary:")
        for i, (class_id, confidence, bbox) in enumerate(zip(detections.class_id, detections.confidence, detections.xyxy)):
            vehicle_type = VEHICLE_CLASSES.get(int(class_id), 'vehicle')
            x1, y1, x2, y2 = bbox
            slot_info = f" → Slot {assigned_slots[i]}" if slots_data and i in assigned_slots else ""
            ocr_info = f" | Plate: {ocr_results[i]['plate']}" if i in ocr_results else " | No plate"
            print(f"   {i+1}. {vehicle_type} (conf: {confidence:.3f}) at [{int(x1)}, {int(y1)}, {int(x2)}, {int(y2)}]{slot_info}{ocr_info}")
        
        # Save annotated image if requested
        if args.save:
            output_path = image_path.parent / f"{image_path.stem}_ocr_test{image_path.suffix}"
            cv2.imwrite(str(output_path), annotated_image)
            print(f"\n💾 Annotated image saved to: {output_path}")
        
        # Display image size info
        h, w = image.shape[:2]
        print(f"\n📏 Image dimensions: {w}x{h} pixels")
        
        # OCR Statistics
        successful_ocr = len(ocr_results)
        print(f"\n📈 OCR Statistics:")
        print(f"   Vehicles detected: {len(detections)}")
        print(f"   Plates read: {successful_ocr}")
        print(f"   Success rate: {successful_ocr/len(detections)*100:.1f}%")
        
    else:
        print("   No vehicles detected.")

if __name__ == "__main__":
    main()
