import cv2
import numpy as np

try:
    import pyzbar.pyzbar as pyzbar
    PYZBAR_AVAILABLE = True
except ImportError:
    PYZBAR_AVAILABLE = False

def scan_qr_mathematical(image_bytes: bytes) -> str:
    """
    Mathematical approach to QR scanning:
    1. Grayscale & Threshold (Mathematical transformation of color space)
    2. Contour detection (Finder patterns 1:1:3:1:1 geometry)
    3. Decode using pyzbar for speed and mathematical accuracy, or OpenCV fallback
    """
    nparr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if image is None:
        return None
        
    # Mathematical Transformation to Grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    if PYZBAR_AVAILABLE:
        # Decode using PyZbar which applies scanline geometry
        decoded_objects = pyzbar.decode(gray)
        if decoded_objects:
            for obj in decoded_objects:
                data = obj.data.decode("utf-8")
                if data:
                    return data
                    
    # Advanced OpenCV's mathematical QRCodeDetector Fallback
    detector = cv2.QRCodeDetector()
    
    # 1. Base test
    data, bbox, _ = detector.detectAndDecode(image)
    if data: return data
    
    # 2. Try with pure grayscale
    data, bbox, _ = detector.detectAndDecode(gray)
    if data: return data
    
    # 3. Create mathematical variants (contrast enhancements and adaptive thresholding)
    variants = []
    
    # Variant A: Histogram Equalization for contrast
    variants.append(cv2.equalizeHist(gray))
    
    # Variant B: Otsu's Thresholding (optimal global boundary)
    _, th_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    variants.append(th_otsu)
    
    # Variant C: Adaptive Gaussian Thresholding (local boundaries)
    th_adapt = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    variants.append(th_adapt)
    
    # Variant D: Blurring then thresholding to remove noisy artifacts around the 1:1:3:1:1 patterns
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, th_blur = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    variants.append(th_blur)

    # Test all mathematical space variants
    for variant in variants:
        data, bbox, _ = detector.detectAndDecode(variant)
        if data:
            return data
            
    # Test multi-scale mathematical variants because OpenCV detector expects specific module sizes
    for scale in [0.5, 2.0]:
        h, w = gray.shape
        resized = cv2.resize(gray, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_LINEAR)
        data, bbox, _ = detector.detectAndDecode(resized)
        if data: return data
        
        # Test Otsu on the scaled image too
        _, th_scaled = cv2.threshold(resized, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        data, bbox, _ = detector.detectAndDecode(th_scaled)
        if data: return data
            
    return None