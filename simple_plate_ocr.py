#!/usr/bin/env python3
"""
simple_plate_ocr.py - Direct OCR test on vehicle crops
"""

import cv2
import numpy as np
import pytesseract
import re
import os

# Set Tesseract path
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

def preprocess_for_ocr(image):
    """Enhanced preprocessing specifically for license plates"""
    # Convert to grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # Resize if too small
    h, w = gray.shape
    if w < 400:
        scale = 400 / w
        gray = cv2.resize(gray, (400, int(h * scale)), interpolation=cv2.INTER_CUBIC)
    
    # Apply CLAHE for contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    
    # Denoising
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    
    # Sharpening
    kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
    gray = cv2.filter2D(gray, -1, kernel)
    
    # Multiple thresholding approaches
    results = []
    
    # Method 1: Adaptive threshold
    adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 3)
    results.append(('adaptive', adaptive))
    
    # Method 2: Otsu threshold
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    results.append(('otsu', otsu))
    
    # Method 3: Simple threshold
    _, simple = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY)
    results.append(('simple', simple))
    
    return results

def read_indian_plate(image):
    """Read Indian license plate with multiple configurations"""
    # Preprocess
    methods = preprocess_for_ocr(image)
    
    # Indian plate patterns
    patterns = [
        r'([A-Z]{2})(\d{2})([A-Z]{1,3})(\d{4})',  # GA03AF5448
        r'([A-Z]{2})\s*(\d{2})\s*([A-Z]{1,3})\s*(\d{4})',  # GA 03 AF 5448
        r'([A-Z]{2})(\d{1,2})([A-Z]{0,3})(\d{3,4})',  # Variations
    ]
    
    all_candidates = []
    
    # Try each preprocessing method
    for method_name, processed_image in methods:
        # Try different PSM modes
        for psm in [6, 7, 8, 11, 12, 13]:
            try:
                config = f'--oem 3 --psm {psm} -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 --dpi 300'
                text = pytesseract.image_to_string(processed_image, config=config)
                
                if text and len(text.strip()) >= 6:
                    clean_text = text.upper().replace(' ', '').replace('-', '').replace('_', '')
                    clean_text = clean_text.replace('O', '0').replace('I', '1')  # Common OCR fixes
                    
                    # Try to match Indian plate patterns
                    for pattern in patterns:
                        match = re.search(pattern, clean_text)
                        if match:
                            groups = match.groups()
                            if len(groups) == 4:
                                # Format as standard Indian plate
                                plate = f"{groups[0]}{groups[1].zfill(2)}{groups[2]}{groups[3].zfill(4)}"
                                all_candidates.append((plate, 0.9, f"{method_name}-PSM{psm}-Match"))
                            else:
                                # Handle partial matches
                                plate = clean_text
                                if len(plate) >= 8:
                                    all_candidates.append((plate, 0.8, f"{method_name}-PSM{psm}-Partial"))
                    
                    # Add raw result
                    if len(clean_text) >= 6:
                        all_candidates.append((clean_text, 0.7, f"{method_name}-PSM{psm}-Raw"))
                    
            except Exception as e:
                print(f"Error {method_name}-PSM{psm}: {e}")
    
    # Sort by confidence and remove duplicates
    all_candidates.sort(key=lambda x: x[1], reverse=True)
    
    seen = set()
    unique_candidates = []
    for plate, conf, method in all_candidates:
        if plate not in seen and len(plate) >= 6:
            seen.add(plate)
            unique_candidates.append((plate, conf, method))
    
    return unique_candidates

def test_vehicle_crops():
    """Test OCR on all vehicle crops"""
    print("🔍 Testing OCR on vehicle crops...")
    
    # Check if vehicle crops exist
    if not os.path.exists('vehicle_crops'):
        print("❌ vehicle_crops directory not found")
        return
    
    # Process each vehicle
    for i in range(1, 4):  # Vehicles 1, 2, 3
        original_path = f'vehicle_crops/vehicle_{i}_original.jpg'
        if not os.path.exists(original_path):
            continue
            
        print(f"\n--- Vehicle {i} ---")
        
        # Load vehicle image
        vehicle_img = cv2.imread(original_path)
        if vehicle_img is None:
            print(f"❌ Failed to load {original_path}")
            continue
        
        # Try to find license plate region using edge detection
        gray = cv2.cvtColor(vehicle_img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter for plate-like regions
        plate_regions = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = w / h
            
            # License plates typically have aspect ratio between 2 and 6
            if 2 < aspect_ratio < 6 and w > 60 and h > 15:
                area = cv2.contourArea(contour)
                if area > 500:
                    plate_regions.append((x, y, w, h, area))
        
        # Sort by area
        plate_regions.sort(key=lambda x: x[4], reverse=True)
        
        print(f"Found {len(plate_regions)} potential plate regions")
        
        if plate_regions:
            # Process top 3 candidates
            for j, (px, py, pw, ph, area) in enumerate(plate_regions[:3]):
                print(f"\n  Plate Region {j+1}: pos=({px},{py}), size=({pw},{ph}), area={area}")
                
                # Extract plate region
                plate_region = vehicle_img[py:py+ph, px:px+pw]
                
                # Apply OCR
                ocr_results = read_indian_plate(plate_region)
                
                if ocr_results:
                    print(f"  OCR Results:")
                    for k, (plate, conf, method) in enumerate(ocr_results[:3]):
                        print(f"    {k+1}. {plate} (conf: {conf:.3f}) - {method}")
                    
                    # Best result
                    best_plate, best_conf, best_method = ocr_results[0]
                    print(f"  🎯 Best: {best_plate} (conf: {best_conf:.3f}) - {best_method}")
                    
                    # Validate Indian format
                    if re.match(r'^[A-Z]{2}\d{2}[A-Z]{1,3}\d{4}$', best_plate):
                        print(f"  ✅ Valid Indian license plate format!")
                    else:
                        print(f"  ⚠️  Format: {best_plate}")
                else:
                    print(f"  ❌ No OCR results from plate region {j+1}")
        else:
            print("  ❌ No license plate regions found")

if __name__ == "__main__":
    test_vehicle_crops()
