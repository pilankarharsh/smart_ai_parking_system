"""
utils/ocr.py

Enhanced OCR for Indian vehicle registration plates.
Multiple OCR engines with fallback for better accuracy.

Indian plate format examples:
    GA 03 Y 3271    (Goa)
    MH 12 AB 1234   (Maharashtra)
    KA 05 MF 4321   (Karnataka)
"""

import re
import cv2
import numpy as np
from typing import Optional

# lazy-load OCR engines
_easyocr_reader = None
_tesseract_available = False


def _get_easyocr_reader():
    global _easyocr_reader
    if _easyocr_reader is None:
        try:
            import easyocr
            _easyocr_reader = easyocr.Reader(["en"], gpu=True, verbose=False)
        except ImportError:
            print("⚠️  EasyOCR not available")
    return _easyocr_reader


def _check_tesseract():
    global _tesseract_available
    if not _tesseract_available:
        try:
            import pytesseract
            # Set Tesseract path for Windows
            pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
            # Test if it works
            version = pytesseract.get_tesseract_version()
            _tesseract_available = True
            print("✅ Tesseract found and configured")
        except Exception as e:
            print(f"⚠️  Tesseract error: {e}")
            _tesseract_available = False
    return _tesseract_available


# Enhanced regex patterns for Indian plates
_PLATE_RE = re.compile(
    r"\b([A-Z]{2})\s?(\d{2})\s?([A-Z]{1,3})\s?(\d{4})\b"
)

# More flexible patterns
_PARTIAL_PLATE_RE = re.compile(
    r"\b([A-Z]{2}\d{2}[A-Z]{1,3}\d{1,4})\b"
)

# Even more flexible - allows common OCR errors
_FLEXIBLE_PLATE_RE = re.compile(
    r"\b([A-Z]{2})\s?(\d{1,2})\s?([A-Z]{0,3})\s?(\d{1,4})\b"
)


def _read_plate_tesseract(processed_image: np.ndarray) -> list:
    """
    Read license plate using Tesseract OCR.
    """
    if not _check_tesseract():
        return []
    
    try:
        import pytesseract
        
        # Configure Tesseract for license plates
        custom_config = r'--oem 3 --psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
        
        # Get detailed OCR results
        data = pytesseract.image_to_data(processed_image, config=custom_config, output_type=pytesseract.Output.DICT)
        
        results = []
        for i in range(len(data['text'])):
            text = data['text'][i].strip()
            conf = int(data['conf'][i]) / 100.0
            
            if text and conf > 0.1:  # Filter low confidence
                results.append((None, text, conf))
        
        return results
    except Exception as e:
        print(f"⚠️  Tesseract error: {e}")
        return []


def _preprocess_crop(crop: np.ndarray) -> np.ndarray:
    """
    Specialized preprocessing for Indian license plates.
    """
    if len(crop.shape) == 3:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    else:
        gray = crop.copy()

    # Aggressive upscaling for small plates
    h, w = gray.shape
    if w < 400:
        scale = 400 / w
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)),
                           interpolation=cv2.INTER_CUBIC)

    # Apply CLAHE for contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    # Denoising
    gray = cv2.bilateralFilter(gray, 9, 75, 75)

    # Sharpening
    kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
    gray = cv2.filter2D(gray, -1, kernel)

    # Multiple thresholding approaches
    # Method 1: Adaptive threshold
    adaptive = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2
    )
    
    # Method 2: Otsu threshold
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Method 3: Simple threshold for high-contrast plates
    _, simple = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    
    # Choose the best result based on text-like features
    results = [adaptive, otsu, simple]
    best_result = adaptive  # default to adaptive
    
    # Simple heuristic: choose result with most balanced black/white ratio
    for result in results:
        white_pixels = np.sum(result == 255)
        black_pixels = np.sum(result == 0)
        ratio = white_pixels / (white_pixels + black_pixels)
        if 0.2 < ratio < 0.8:  # Reasonable text ratio
            best_result = result
            break
    
    # Final cleanup
    kernel = np.ones((2, 2), np.uint8)
    best_result = cv2.morphologyEx(best_result, cv2.MORPH_CLOSE, kernel)
    
    return best_result


def read_plate(crop: np.ndarray, expected_slot: str = None) -> tuple[Optional[str], float]:
    """
    Multi-engine OCR with confidence calibration for Indian license plates.
    """
    # Convert to grayscale
    if len(crop.shape) == 3:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    else:
        gray = crop.copy()
    
    # Find plate regions with enhanced filtering
    plate_regions = []
    
    # Method 1: Enhanced Canny with morphological operations
    edges = cv2.Canny(gray, 30, 200)
    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = w / h
        area = cv2.contourArea(contour)
        
        # More specific filtering for Indian plates
        if (2.5 < aspect_ratio < 6.0 and w > 100 and h > 25 and area > 2000 and area < 12000):
            plate_regions.append((x, y, w, h, area, 'canny_enhanced'))
    
    # Method 2: Adaptive threshold with noise reduction
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    adaptive = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    contours2, _ = cv2.findContours(adaptive, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for contour in contours2:
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = w / h
        area = cv2.contourArea(contour)
        
        if (2.0 < aspect_ratio < 7.0 and w > 80 and h > 20 and area > 1500 and area < 10000):
            plate_regions.append((x, y, w, h, area, 'adaptive'))
    
    # Remove duplicates and sort by area
    unique_regions = []
    seen_positions = set()
    
    for x, y, w, h, area, method in plate_regions:
        pos_key = (x//15, y//15)
        if pos_key not in seen_positions:
            seen_positions.add(pos_key)
            unique_regions.append((x, y, w, h, area, method))
    
    unique_regions.sort(key=lambda x: x[4], reverse=True)
    
    if not unique_regions:
        return None, 0.0
    
    # Test regions with enhanced OCR
    best_results = []
    
    for i, (x, y, w, h, area, method) in enumerate(unique_regions[:2]):
        print(f"    Plate region {i+1}: pos=({x},{y}), size=({w}x{h}), area={area}, method={method}")
        
        # Extract plate region with more padding
        padding = 8
        x_padded = max(0, x - padding)
        y_padded = max(0, y - padding)
        w_padded = min(crop.shape[1] - x_padded, w + 2 * padding)
        h_padded = min(crop.shape[0] - y_padded, h + 2 * padding)
        
        plate_region = crop[y_padded:y_padded+h_padded, x_padded:x_padded+w_padded]
        
        # Enhanced OCR with multiple approaches
        ocr_results = enhanced_ocr_pipeline(plate_region, i+1)
        best_results.extend(ocr_results)
    
    if best_results:
        # Sort by confidence and return best
        best_results.sort(key=lambda x: x[1], reverse=True)
        best_plate, best_conf, best_method = best_results[0]
        
        # Validate Indian plate format
        if re.match(r'^[A-Z]{2}\d{2}[A-Z]{1,3}\d{4}$', best_plate):
            print(f"✅ Indian plate detected: {best_plate} (conf: {best_conf:.3f}) - {best_method}")
            return best_plate, round(best_conf, 3)
        else:
            print(f"⚠️  Partial plate: {best_plate} (conf: {best_conf:.3f}) - {best_method}")
            return best_plate, round(best_conf, 3)
    
    return None, 0.0

def enhanced_ocr_pipeline(plate_region: np.ndarray, region_idx: int) -> list:
    """Enhanced OCR pipeline with multiple preprocessing approaches."""
    results = []
    
    # Preprocess for OCR
    if len(plate_region.shape) == 3:
        gray_plate = cv2.cvtColor(plate_region, cv2.COLOR_BGR2GRAY)
    else:
        gray_plate = plate_region.copy()
    
    # Resize to optimal size
    h_plate, w_plate = gray_plate.shape
    if w_plate < 500:
        scale = 500 / w_plate
        gray_plate = cv2.resize(gray_plate, (500, int(h_plate * scale)), interpolation=cv2.INTER_CUBIC)
    
    # Multiple preprocessing approaches
    preprocessing_methods = []
    
    # Method 1: Aggressive CLAHE
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(4, 4))
    enhanced1 = clahe.apply(gray_plate)
    preprocessing_methods.append(('clahe_aggressive', enhanced1))
    
    # Method 2: Bilateral + CLAHE
    bilateral = cv2.bilateralFilter(gray_plate, 15, 80, 80)
    enhanced2 = clahe.apply(bilateral)
    preprocessing_methods.append(('bilateral_clahe', enhanced2))
    
    # Method 3: Sharpening + CLAHE
    kernel = np.array([[-2, -2, -2], [-2, 17, -2], [-2, -2, -2]])
    sharpened = cv2.filter2D(gray_plate, -1, kernel)
    enhanced3 = clahe.apply(sharpened)
    preprocessing_methods.append(('sharpen_clahe', enhanced3))
    
    # Method 4: Histogram equalization + CLAHE
    hist_eq = cv2.equalizeHist(gray_plate)
    enhanced4 = clahe.apply(hist_eq)
    preprocessing_methods.append(('histeq_clahe', enhanced4))
    
    # Try Tesseract with multiple configurations
    tesseract_results = try_tesseract_enhanced(preprocessing_methods)
    results.extend(tesseract_results)
    
    # Try EasyOCR as fallback
    easyocr_results = try_easyocr_enhanced(preprocessing_methods)
    results.extend(easyocr_results)
    
    return results

def try_tesseract_enhanced(preprocessing_methods: list) -> list:
    """Enhanced Tesseract OCR with multiple configurations."""
    try:
        import pytesseract
        pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        
        results = []
        
        for method_name, processed_image in preprocessing_methods:
            # Multiple thresholding approaches
            threshold_methods = []
            
            # Adaptive thresholds with different parameters
            adaptive1 = cv2.adaptiveThreshold(processed_image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 4)
            threshold_methods.append(('adaptive1', adaptive1))
            
            adaptive2 = cv2.adaptiveThreshold(processed_image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 3)
            threshold_methods.append(('adaptive2', adaptive2))
            
            # Otsu threshold
            _, otsu = cv2.threshold(processed_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            threshold_methods.append(('otsu', otsu))
            
            # Simple thresholds
            _, simple1 = cv2.threshold(processed_image, 130, 255, cv2.THRESH_BINARY)
            threshold_methods.append(('simple1', simple1))
            
            _, simple2 = cv2.threshold(processed_image, 110, 255, cv2.THRESH_BINARY)
            threshold_methods.append(('simple2', simple2))
            
            for thresh_name, thresh_image in threshold_methods:
                # Multiple PSM modes optimized for license plates
                psm_modes = [6, 7, 8, 11, 12]
                
                for psm in psm_modes:
                    try:
                        config = f'--oem 3 --psm {psm} -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 --dpi 300'
                        text = pytesseract.image_to_string(thresh_image, config=config)
                        
                        if text and len(text.strip()) >= 6:
                            # Enhanced text cleaning
                            clean_text = text.upper()
                            clean_text = re.sub(r'\s+', '', clean_text)
                            clean_text = re.sub(r'[^A-Z0-9]', '', clean_text)
                            
                            # Advanced character corrections
                            corrections = {
                                'O': '0', 'I': '1', 'L': '1', 'S': '5', 'Z': '2',
                                'G': '6', 'B': '8', 'T': '7', 'Y': '4', 'F': '7'
                            }
                            for old, new in corrections.items():
                                clean_text = clean_text.replace(old, new)
                            
                            # Validate and format
                            if len(clean_text) >= 6:
                                formatted_plate = format_indian_plate(clean_text)
                                if formatted_plate:
                                    confidence = calculate_ocr_confidence(clean_text, formatted_plate)
                                    results.append((formatted_plate, confidence, f"Tesseract-{method_name}-{thresh_name}-PSM{psm}"))
                                
                    except Exception:
                        continue
        
        return results
        
    except ImportError:
        return []
    except Exception:
        return []

def try_easyocr_enhanced(preprocessing_methods: list) -> list:
    """Enhanced EasyOCR with better preprocessing."""
    try:
        import easyocr
        reader = easyocr.Reader(['en'], gpu=False, verbose=False)
        
        results = []
        
        for method_name, processed_image in preprocessing_methods:
            try:
                ocr_results = reader.readtext(processed_image, allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789', detail=1)
                
                for (bbox, text, conf) in ocr_results:
                    if text and conf > 0.05:  # Very low threshold for testing
                        # Enhanced text cleaning
                        clean_text = text.upper().replace(' ', '').replace('-', '').replace('_', '')
                        clean_text = re.sub(r'[^A-Z0-9]', '', clean_text)
                        
                        # Character corrections
                        corrections = {'O': '0', 'I': '1', 'L': '1', 'S': '5', 'Z': '2', 'G': '6', 'B': '8'}
                        for old, new in corrections.items():
                            clean_text = clean_text.replace(old, new)
                        
                        if len(clean_text) >= 6:
                            formatted_plate = format_indian_plate(clean_text)
                            if formatted_plate:
                                # Boost EasyOCR confidence
                                boosted_conf = min(0.95, conf * 2.0)
                                results.append((formatted_plate, boosted_conf, f"EasyOCR-{method_name}"))
                                
            except Exception:
                continue
        
        return results
        
    except ImportError:
        return []
    except Exception:
        return []

def format_indian_plate(text: str) -> Optional[str]:
    """Format text to Indian license plate standard."""
    # Remove any remaining non-alphanumeric characters
    text = re.sub(r'[^A-Z0-9]', '', text)
    
    if len(text) < 6:
        return None
    
    # Indian plate patterns
    patterns = [
        r'([A-Z]{2})(\d{2})([A-Z]{1,3})(\d{4})',
        r'([A-Z]{2})(\d{1,2})([A-Z]{0,3})(\d{3,4})',
        r'([A-Z]{2})(\d{2})([A-Z]{0,3})(\d{1,4})',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            groups = match.groups()
            if len(groups) == 4:
                state = groups[0]
                district = groups[1].zfill(2)
                series = groups[2]
                number = groups[3].zfill(4)
                return f"{state}{district}{series}{number}"
    
    return None

def calculate_ocr_confidence(original_text: str, formatted_plate: str) -> float:
    """Calculate confidence based on text quality."""
    base_conf = 0.7
    
    # Boost for proper length
    if len(formatted_plate) >= 10:
        base_conf += 0.1
    
    # Boost for proper format
    if re.match(r'^[A-Z]{2}\d{2}[A-Z]{1,3}\d{4}$', formatted_plate):
        base_conf += 0.15
    
    # Reduce for common OCR errors
    error_patterns = ['5555', 'AAAA', '1111', '0000']
    for pattern in error_patterns:
        if pattern in formatted_plate:
            base_conf -= 0.1
    
    return min(0.95, max(0.5, base_conf))

def calculate_plate_similarity(detected: str, known: str) -> float:
    """Calculate similarity between detected and known plate."""
    if not detected or not known:
        return 0.0
    
    # Simple character-by-character similarity
    matches = sum(1 for a, b in zip(detected, known) if a == b)
    total = max(len(detected), len(known))
    
    return matches / total if total > 0 else 0.0

def try_tesseract(plate_region: np.ndarray, region_idx: int) -> list:
    """Try Tesseract OCR with enhanced preprocessing."""
    try:
        import pytesseract
        pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        
        # Preprocess for Tesseract
        if len(plate_region.shape) == 3:
            gray_plate = cv2.cvtColor(plate_region, cv2.COLOR_BGR2GRAY)
        else:
            gray_plate = plate_region.copy()
        
        # Resize for better OCR
        h_plate, w_plate = gray_plate.shape
        if w_plate < 400:
            scale = 400 / w_plate
            gray_plate = cv2.resize(gray_plate, (400, int(h_plate * scale)), interpolation=cv2.INTER_CUBIC)
        
        # Multiple preprocessing methods
        methods = []
        
        # Method 1: CLAHE enhancement
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray_plate)
        methods.append(('clahe', enhanced))
        
        # Method 2: Bilateral filter + CLAHE
        bilateral = cv2.bilateralFilter(gray_plate, 9, 75, 75)
        enhanced2 = clahe.apply(bilateral)
        methods.append(('bilateral_clahe', enhanced2))
        
        # Method 3: Sharpening + CLAHE
        kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
        sharpened = cv2.filter2D(gray_plate, -1, kernel)
        enhanced3 = clahe.apply(sharpened)
        methods.append(('sharpen_clahe', enhanced3))
        
        results = []
        
        for method_name, processed_image in methods:
            # Multiple thresholding approaches
            threshold_methods = []
            
            # Adaptive threshold
            adaptive = cv2.adaptiveThreshold(processed_image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 3)
            threshold_methods.append(('adaptive', adaptive))
            
            # Otsu threshold
            _, otsu = cv2.threshold(processed_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            threshold_methods.append(('otsu', otsu))
            
            # Simple thresholds
            _, simple1 = cv2.threshold(processed_image, 120, 255, cv2.THRESH_BINARY)
            threshold_methods.append(('simple1', simple1))
            
            _, simple2 = cv2.threshold(processed_image, 100, 255, cv2.THRESH_BINARY)
            threshold_methods.append(('simple2', simple2))
            
            for thresh_name, thresh_image in threshold_methods:
                for psm in [6, 7, 8, 11, 12, 13]:
                    try:
                        config = f'--oem 3 --psm {psm} -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 --dpi 300'
                        text = pytesseract.image_to_string(thresh_image, config=config)
                        
                        if text and len(text.strip()) >= 6:
                            # Clean text
                            clean_text = text.upper()
                            clean_text = re.sub(r'\s+', '', clean_text)
                            clean_text = re.sub(r'[^A-Z0-9]', '', clean_text)
                            
                            # Common OCR corrections
                            clean_text = clean_text.replace('O', '0')
                            clean_text = clean_text.replace('I', '1')
                            clean_text = clean_text.replace('S', '5')
                            clean_text = clean_text.replace('Z', '2')
                            clean_text = clean_text.replace('G', '6')
                            clean_text = clean_text.replace('B', '8')
                            
                            # Validate minimum length
                            if len(clean_text) >= 6:
                                # Indian plate patterns
                                patterns = [
                                    r'([A-Z]{2})(\d{2})([A-Z]{1,3})(\d{4})',
                                    r'([A-Z]{2})\s*(\d{2})\s*([A-Z]{1,3})\s*(\d{4})',
                                    r'([A-Z]{2})(\d{1,2})([A-Z]{0,3})(\d{3,4})',
                                ]
                                
                                for pattern in patterns:
                                    match = re.search(pattern, clean_text)
                                    if match:
                                        groups = match.groups()
                                        if len(groups) == 4:
                                            state = groups[0]
                                            district = groups[1].zfill(2)
                                            series = groups[2]
                                            number = groups[3].zfill(4)
                                            plate = f"{state}{district}{series}{number}"
                                            results.append((plate, 0.9, f"Tesseract-{method_name}-{thresh_name}-PSM{psm}"))
                                
                                # Add as partial match
                                if len(clean_text) >= 8:
                                    results.append((clean_text, 0.8, f"Tesseract-{method_name}-{thresh_name}-PSM{psm}-Partial"))
                                elif len(clean_text) >= 6:
                                    results.append((clean_text, 0.7, f"Tesseract-{method_name}-{thresh_name}-PSM{psm}-Short"))
                            
                    except Exception:
                        continue
        
        return results
        
    except ImportError:
        return []
    except Exception:
        return []

def try_easyocr(plate_region: np.ndarray, region_idx: int) -> list:
    """Try EasyOCR with enhanced preprocessing."""
    try:
        import easyocr
        reader = easyocr.Reader(['en'], gpu=False, verbose=False)
        
        # Preprocess for EasyOCR
        if len(plate_region.shape) == 3:
            gray_plate = cv2.cvtColor(plate_region, cv2.COLOR_BGR2GRAY)
        else:
            gray_plate = plate_region.copy()
        
        # Resize for better OCR
        h_plate, w_plate = gray_plate.shape
        if w_plate < 400:
            scale = 400 / w_plate
            gray_plate = cv2.resize(gray_plate, (400, int(h_plate * scale)), interpolation=cv2.INTER_CUBIC)
        
        # Multiple preprocessing methods
        methods = []
        
        # Method 1: CLAHE enhancement
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray_plate)
        methods.append(('clahe', enhanced))
        
        # Method 2: Bilateral filter + CLAHE
        bilateral = cv2.bilateralFilter(gray_plate, 9, 75, 75)
        enhanced2 = clahe.apply(bilateral)
        methods.append(('bilateral_clahe', enhanced2))
        
        # Method 3: Sharpening + CLAHE
        kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
        sharpened = cv2.filter2D(gray_plate, -1, kernel)
        enhanced3 = clahe.apply(sharpened)
        methods.append(('sharpen_clahe', enhanced3))
        
        results = []
        
        for method_name, processed_image in methods:
            try:
                ocr_results = reader.readtext(processed_image, allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')
                
                for (bbox, text, conf) in ocr_results:
                    if text and conf > 0.1:  # Lower threshold for testing
                        # Clean text
                        clean_text = text.upper().replace(' ', '').replace('-', '').replace('_', '')
                        clean_text = re.sub(r'[^A-Z0-9]', '', clean_text)
                        
                        # Common OCR corrections
                        clean_text = clean_text.replace('O', '0')
                        clean_text = clean_text.replace('I', '1')
                        clean_text = clean_text.replace('S', '5')
                        clean_text = clean_text.replace('Z', '2')
                        clean_text = clean_text.replace('G', '6')
                        clean_text = clean_text.replace('B', '8')
                        
                        # Validate minimum length
                        if len(clean_text) >= 6:
                            # Indian plate patterns
                            patterns = [
                                r'([A-Z]{2})(\d{2})([A-Z]{1,3})(\d{4})',
                                r'([A-Z]{2})\s*(\d{2})\s*([A-Z]{1,3})\s*(\d{4})',
                                r'([A-Z]{2})(\d{1,2})([A-Z]{0,3})(\d{3,4})',
                            ]
                            
                            for pattern in patterns:
                                match = re.search(pattern, clean_text)
                                if match:
                                    groups = match.groups()
                                    if len(groups) == 4:
                                        # Format properly: XX00XX0000
                                        state = groups[0]
                                        district = groups[1].zfill(2)
                                        series = groups[2]
                                        number = groups[3].zfill(4)
                                        plate = f"{state}{district}{series}{number}"
                                        # Calibrate confidence for EasyOCR
                                        calibrated_conf = min(0.95, conf * 1.5)  # Boost confidence
                                        results.append((plate, calibrated_conf, f"EasyOCR-{method_name}-Match"))
                            
                            # Add as partial match
                            if len(clean_text) >= 8:
                                calibrated_conf = min(0.85, conf * 1.3)
                                results.append((clean_text, calibrated_conf, f"EasyOCR-{method_name}-Partial"))
                            elif len(clean_text) >= 6:
                                calibrated_conf = min(0.75, conf * 1.2)
                                results.append((clean_text, calibrated_conf, f"EasyOCR-{method_name}-Short"))
            except Exception:
                continue
        
        return results
        
    except ImportError:
        return []
    except Exception:
        return []


def crop_from_bbox(frame: np.ndarray, xyxy: list, padding: int = 8) -> np.ndarray:
    """
    Extract a padded crop from a frame given [x1,y1,x2,y2] bounding box.
    """
    x1, y1, x2, y2 = [int(v) for v in xyxy]
    h, w = frame.shape[:2]
    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(w, x2 + padding)
    y2 = min(h, y2 + padding)
    return frame[y1:y2, x1:x2]
