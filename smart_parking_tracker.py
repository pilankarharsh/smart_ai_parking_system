#!/usr/bin/env python3
"""
smart_parking_tracker.py - Complete parking system with vehicle lifecycle tracking
"""

import cv2
import numpy as np
from ultralytics import YOLO
import supervision as sv
from datetime import datetime
from collections import defaultdict
import json
import time

from utils.slot_manager import SlotManager
from utils.ocr import read_plate

class ParkingEventTracker:
    """Track vehicle parking events (entry, parked, exit)"""
    
    def __init__(self):
        self.vehicle_states = {}  # {tracker_id: state}
        self.parking_events = []   # List of all parking events
        self.slot_history = defaultdict(list)  # {slot_id: [events]}
        
    def update_vehicle_state(self, tracker_id, bbox, slot_id, confidence):
        """Update vehicle state and detect parking events"""
        current_time = datetime.now()
        
        # Initialize vehicle state if new
        if tracker_id not in self.vehicle_states:
            self.vehicle_states[tracker_id] = {
                'first_seen': current_time,
                'last_seen': current_time,
                'current_slot': None,
                'previous_slot': None,
                'parked_time': None,
                'plate_number': None,
                'plate_confidence': 0.0,
                'confidence_history': [],
                'state': 'entering',  # entering, parked, exiting
                'parking_duration': 0
            }
        
        state = self.vehicle_states[tracker_id]
        state['last_seen'] = current_time
        state['confidence_history'].append(confidence)
        state['previous_slot'] = state['current_slot']
        state['current_slot'] = slot_id
        
        # Detect state changes
        event_detected = None
        
        # Check for parking event
        if state['state'] == 'entering' and slot_id and self._is_parked(bbox, slot_id):
            state['state'] = 'parked'
            state['parked_time'] = current_time
            event_detected = {
                'type': 'parked',
                'tracker_id': tracker_id,
                'slot_id': slot_id,
                'timestamp': current_time.isoformat(),
                'bbox': bbox.tolist(),
                'confidence': confidence
            }
            
        # Check for exit event
        elif state['state'] == 'parked' and (not slot_id or self._is_exiting(bbox)):
            state['state'] = 'exiting'
            if state['parked_time']:
                duration = (current_time - state['parked_time']).total_seconds()
                state['parking_duration'] = duration
            event_detected = {
                'type': 'exiting',
                'tracker_id': tracker_id,
                'slot_id': state['previous_slot'],
                'timestamp': current_time.isoformat(),
                'bbox': bbox.tolist(),
                'confidence': confidence,
                'parking_duration': state['parking_duration']
            }
            
        # Check for re-entering
        elif state['state'] == 'exiting' and slot_id and not self._is_exiting(bbox):
            state['state'] = 'entering'
            event_detected = {
                'type': 're-entering',
                'tracker_id': tracker_id,
                'slot_id': slot_id,
                'timestamp': current_time.isoformat(),
                'bbox': bbox.tolist(),
                'confidence': confidence
            }
        
        # Record event
        if event_detected:
            self.parking_events.append(event_detected)
            if slot_id:
                self.slot_history[slot_id].append(event_detected)
            
        return event_detected
    
    def _is_parked(self, bbox, slot_id):
        """Check if vehicle is properly parked in slot"""
        # Simple heuristic: vehicle has stable position in slot
        if len(self.vehicle_states) == 0:
            return False
            
        tracker_id = None
        for tid, state in self.vehicle_states.items():
            if state['current_slot'] == slot_id:
                tracker_id = tid
                break
        
        if tracker_id is None:
            return True  # New vehicle in slot
            
        state = self.vehicle_states[tracker_id]
        
        # Check if vehicle has been in same slot for some time
        time_in_slot = (datetime.now() - state['last_seen']).total_seconds()
        avg_confidence = np.mean(state['confidence_history'][-5:]) if state['confidence_history'] else 0
        
        return time_in_slot < 2.0 and avg_confidence > 0.7
    
    def _is_exiting(self, bbox):
        """Check if vehicle is exiting (moving away from slots)"""
        # Simple heuristic: vehicle is moving towards image edges
        x1, y1, x2, y2 = bbox
        image_center_x, image_center_y = 960, 540  # Assuming 1920x1080 image
        vehicle_center_x = (x1 + x2) / 2
        vehicle_center_y = (y1 + y2) / 2
        
        # Distance from center
        distance_from_center = np.sqrt((vehicle_center_x - image_center_x)**2 + 
                                      (vehicle_center_y - image_center_y)**2)
        
        return distance_from_center > 600  # Far from center likely exiting
    
    def update_plate_number(self, tracker_id, plate_number, confidence):
        """Update plate number for tracked vehicle"""
        if tracker_id in self.vehicle_states:
            state = self.vehicle_states[tracker_id]
            # Only update if confidence is higher
            if confidence > state['plate_confidence']:
                state['plate_number'] = plate_number
                state['plate_confidence'] = confidence
                
                # Add plate update event
                event = {
                    'type': 'plate_update',
                    'tracker_id': tracker_id,
                    'plate_number': plate_number,
                    'confidence': confidence,
                    'timestamp': datetime.now().isoformat()
                }
                self.parking_events.append(event)
    
    def get_summary(self):
        """Get parking summary"""
        summary = {
            'total_events': len(self.parking_events),
            'active_vehicles': len([v for v in self.vehicle_states.values() if v['state'] != 'exiting']),
            'parked_vehicles': len([v for v in self.vehicle_states.values() if v['state'] == 'parked']),
            'events_by_type': defaultdict(int),
            'slot_utilization': defaultdict(int)
        }
        
        for event in self.parking_events:
            summary['events_by_type'][event['type']] += 1
            if 'slot_id' in event:
                summary['slot_utilization'][event['slot_id']] += 1
        
        return summary

def test_parking_lifecycle():
    """Test complete parking lifecycle tracking"""
    print("🅿️  SMART PARKING LIFECYCLE TRACKER")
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
    
    # Initialize components
    model = YOLO('yolov8s.pt')
    tracker = sv.ByteTrack()
    slots = SlotManager('slots_config.json')
    event_tracker = ParkingEventTracker()
    
    # Run detection and tracking
    print("🎯 Running detection and tracking...")
    results = model(image, conf=0.6)
    detections = sv.Detections.from_ultralytics(results[0])
    
    # Filter for cars only
    car_mask = detections.class_id == 2
    detections = detections[car_mask]
    
    print(f"🚗 Detected {len(detections)} cars")
    
    # Apply tracking
    tracked_detections = tracker.update_with_detections(detections)
    print(f"📊 Tracked {len(tracked_detections)} vehicles")
    
    # Process each tracked vehicle
    for i, (bbox, conf, class_id, tracker_id) in enumerate(zip(
        tracked_detections.xyxy,
        tracked_detections.confidence,
        tracked_detections.class_id,
        tracked_detections.tracker_id
    )):
        if tracker_id is None:
            continue
            
        tracker_id = int(tracker_id)
        
        # Calculate centroid and slot
        x1, y1, x2, y2 = bbox
        cx = float((x1 + x2) / 2)
        cy = float((y1 + y2) / 2)
        slot_id = slots.get_slot_for_centroid(cx, cy)
        
        print(f"\n🚗 Vehicle {tracker_id}:")
        print(f"  Position: ({cx:.1f}, {cy:.1f})")
        print(f"  Slot: {slot_id}")
        print(f"  Confidence: {conf:.3f}")
        
        # Update vehicle state and detect events
        event = event_tracker.update_vehicle_state(tracker_id, bbox, slot_id, conf)
        
        if event:
            print(f"  🎯 EVENT: {event['type'].upper()}")
            if event['type'] == 'parked':
                print(f"     Vehicle parked in {event['slot_id']}")
                # Run OCR when parked
                crop = image[int(y1):int(y2), int(x1):int(x2)]
                plate_result, plate_conf = read_plate(crop, slot_id)
                
                if plate_result:
                    print(f"     🪖 Plate: {plate_result} (conf: {plate_conf:.3f})")
                    event_tracker.update_plate_number(tracker_id, plate_result, plate_conf)
                else:
                    print(f"     ❌ Could not read plate")
            
            elif event['type'] == 'exiting':
                print(f"     Vehicle leaving {event['slot_id']}")
                state = event_tracker.vehicle_states[tracker_id]
                if state['plate_number']:
                    print(f"     🪖 Exiting plate: {state['plate_number']}")
                if event['parking_duration']:
                    duration_mins = event['parking_duration'] / 60
                    print(f"     ⏱️  Parked for: {duration_mins:.1f} minutes")
        
        # Show current state
        state = event_tracker.vehicle_states[tracker_id]
        print(f"  State: {state['state']}")
        if state['plate_number']:
            print(f"  Plate: {state['plate_number']}")
    
    # Show summary
    print(f"\n📊 PARKING SUMMARY:")
    summary = event_tracker.get_summary()
    print(f"  Total events: {summary['total_events']}")
    print(f"  Active vehicles: {summary['active_vehicles']}")
    print(f"  Parked vehicles: {summary['parked_vehicles']}")
    print(f"  Events by type: {dict(summary['events_by_type'])}")
    
    # Show slot utilization
    print(f"\n🅿️  SLOT UTILIZATION:")
    for slot_id, count in summary['slot_utilization'].items():
        print(f"  {slot_id}: {count} events")
    
    # Save events to file
    events_file = 'parking_events.json'
    with open(events_file, 'w') as f:
        json.dump(event_tracker.parking_events, f, indent=2, default=str)
    print(f"\n💾 Events saved to: {events_file}")
    
    # Create annotated image
    annotated_image = image.copy()
    
    # Draw slots
    for slot_id, slot in slots.slots.items():
        polygon = np.array(list(slot.polygon.exterior.coords), np.int32)
        color = (0, 255, 0) if slot_id == 'P2' else (255, 255, 0)
        cv2.polylines(annotated_image, [polygon], True, color, 2)
        cv2.putText(annotated_image, slot_id, tuple(polygon[0]), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    
    # Draw vehicles with states
    for tracker_id, state in event_tracker.vehicle_states.items():
        if 'current_bbox' not in state:
            continue
            
        bbox = state['current_bbox']
        x1, y1, x2, y2 = bbox
        
        # Color based on state
        if state['state'] == 'parked':
            color = (0, 255, 0)  # Green for parked
        elif state['state'] == 'entering':
            color = (255, 255, 0)  # Yellow for entering
        else:  # exiting
            color = (0, 0, 255)  # Red for exiting
        
        cv2.rectangle(annotated_image, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        
        # Draw info
        info_text = f"ID:{tracker_id} {state['state']}"
        if state['plate_number']:
            info_text += f" {state['plate_number']}"
        
        cv2.putText(annotated_image, info_text, (int(x1), int(y1)-10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    cv2.imwrite('parking_lifecycle_result.jpg', annotated_image)
    print(f"💾 Annotated image saved: parking_lifecycle_result.jpg")

if __name__ == "__main__":
    import os
    test_parking_lifecycle()
