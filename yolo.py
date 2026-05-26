import cv2
import numpy as np
import pytesseract
from PIL import Image
from ultralytics import YOLO
import json
from difflib import SequenceMatcher
from datetime import datetime
import os
import sys
import easyocr


class SemanticScreenshotComparator:
    def __init__(self, yolo_model_path='yolov8n.pt', ocr_confidence_threshold=30,
                 element_similarity_threshold=0.4, matching_similarity_threshold=0.8):

        self.yolo_model = YOLO(yolo_model_path)
        self.ocr_confidence_threshold = ocr_confidence_threshold
        self.element_similarity_threshold = element_similarity_threshold
        self.matching_similarity_threshold = matching_similarity_threshold
        self.ocr_reader = easyocr.Reader(['en'], gpu=False)
    
    def detect_elements_in_image(self, image_path):
        img = cv2.imread(image_path)
        
        if img is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_rgb_color = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        detected_elements = []
        
        results = self.yolo_model(img_rgb_color)
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                confidence = float(box.conf[0])
                class_id = int(box.cls[0])
                class_name = result.names[class_id]
                
                region_text = self.extract_text_from_region(img_rgb_color, x1, y1, x2, y2)
                
                detected_elements.append({
                    'type': class_name,
                    'confidence': confidence,
                    'bounding_box': {'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2},
                    'text_content': region_text,
                    'center': {'x': (x1 + x2) // 2, 'y': (y1 + y2) // 2},
                    'area': (x2 - x1) * (y2 - y1)
                })
        
        full_text_regions = self.extract_all_text(img_rgb_color)
        
        for text_region in full_text_regions:
            is_duplicate = False
            for element in detected_elements:
                if self.bounding_boxes_overlap(text_region['bounding_box'], element['bounding_box']):
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                detected_elements.append({
                    'type': 'text',
                    'confidence': 0.9,
                    'bounding_box': text_region['bounding_box'],
                    'text_content': text_region['text'],
                    'center': text_region['center'],
                    'area': text_region['area']
                })
        
        return detected_elements, img.shape
    
    def extract_text_from_region(self, img, x1, y1, x2, y2):
        region = img[y1:y2, x1:x2]

        try:
            results = self.ocr_reader.readtext(region, detail=0)
            text = ' '.join(results)
            return text.strip()
        except:
            return ""
    
    def extract_all_text(self, img_rgb):
        text_regions = []

        try:
            results = self.ocr_reader.readtext(img_rgb, detail=1)

            for (bbox, text, confidence) in results:
                if confidence > 0.3:
                    bbox = np.array(bbox)
                    x1 = int(np.min(bbox[:, 0]))
                    y1 = int(np.min(bbox[:, 1]))
                    x2 = int(np.max(bbox[:, 0]))
                    y2 = int(np.max(bbox[:, 1]))

                    if text.strip():
                        text_regions.append({
                            'text': text.strip(),
                            'bounding_box': {'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2},
                            'center': {
                                'x': (x1 + x2) // 2,
                                'y': (y1 + y2) // 2
                            },
                            'area': (x2 - x1) * (y2 - y1),
                            'confidence': confidence
                        })
        except Exception as e:
            print(f"Warning: OCR error occurred: {e}")

        return text_regions
    
    def bounding_boxes_overlap(self, box1, box2, threshold=0.3):
        x1 = max(box1['x1'], box2['x1'])
        y1 = max(box1['y1'], box2['y1'])
        x2 = min(box1['x2'], box2['x2'])
        y2 = min(box1['y2'], box2['y2'])
        
        if x2 <= x1 or y2 <= y1:
            return False
        
        intersection = (x2 - x1) * (y2 - y1)
        area1 = (box1['x2'] - box1['x1']) * (box1['y2'] - box1['y1'])
        area2 = (box2['x2'] - box2['x1']) * (box2['y2'] - box2['y1'])
        
        if min(area1, area2) == 0:
            return False
        
        iou = intersection / float(min(area1, area2))
        return iou > threshold
    
    def classify_element_type(self, element, image_shape):
        area = element.get('area', 0)
        total_area = image_shape[0] * image_shape[1]
        area_ratio = area / total_area if total_area > 0 else 0
        
        element_type = element.get('type', 'unknown')
        
        if area_ratio > 0.05:
            return 'large_element'
        elif area_ratio > 0.01:
            return 'medium_element'
        else:
            return 'small_element'
    
    def compare_elements(self, elements1, elements2, img1_shape, img2_shape):
        missing_in_img2 = []
        added_in_img2 = []
        changed_in_img2 = []
        
        matched_indices = set()
        
        max_x = max(img1_shape[1], img2_shape[1])
        max_y = max(img1_shape[0], img2_shape[0])
        
        for i, elem1 in enumerate(elements1):
            best_match = None
            best_similarity = 0
            
            for j, elem2 in enumerate(elements2):
                if j in matched_indices:
                    continue
                
                pos1_x = elem1['center']['x'] / max_x
                pos1_y = elem1['center']['y'] / max_y
                pos2_x = elem2['center']['x'] / max_x
                pos2_y = elem2['center']['y'] / max_y
                
                position_distance = np.sqrt((pos1_x - pos2_x) ** 2 + (pos1_y - pos2_y) ** 2)
                
                text1 = elem1.get('text_content', '').lower()
                text2 = elem2.get('text_content', '').lower()
                text_similarity = SequenceMatcher(None, text1, text2).ratio() if text1 or text2 else 1.0
                
                type1 = self.classify_element_type(elem1, img1_shape)
                type2 = self.classify_element_type(elem2, img2_shape)
                type_similarity = 1.0 if type1 == type2 else 0.5
                
                similarity = (
                    0.3 * (1 - position_distance) +
                    0.4 * text_similarity +
                    0.3 * type_similarity
                )
                
                if similarity > best_similarity and similarity > self.element_similarity_threshold:
                    best_similarity = similarity
                    best_match = (j, elem2)
            
            if best_match:
                matched_indices.add(best_match[0])
                elem2 = best_match[1]
                
                if best_similarity < self.matching_similarity_threshold:
                    changed_in_img2.append({
                        'element': elem1,
                        'matched_element': elem2,
                        'similarity': best_similarity,
                        'element_type': self.classify_element_type(elem1, img1_shape)
                    })
            else:
                missing_in_img2.append({
                    'element': elem1,
                    'element_type': self.classify_element_type(elem1, img1_shape),
                    'text_content': elem1.get('text_content', ''),
                    'location': elem1['center']
                })
        
        for j, elem2 in enumerate(elements2):
            if j not in matched_indices:
                added_in_img2.append({
                    'element': elem2,
                    'element_type': self.classify_element_type(elem2, img2_shape),
                    'text_content': elem2.get('text_content', ''),
                    'location': elem2['center']
                })
        
        return missing_in_img2, added_in_img2, changed_in_img2
    
    def generate_semantic_report(self, missing, added, changed, img1_path, img2_path):
        report_lines = []
        report_lines.append("=" * 80)
        report_lines.append("SCREENSHOT COMPARISON REPORT")
        report_lines.append("=" * 80)
        report_lines.append("")
        report_lines.append(f"Original Image: {os.path.basename(img1_path)}")
        report_lines.append(f"New Image:      {os.path.basename(img2_path)}")
        report_lines.append("")
        
        if missing:
            report_lines.append("MISSING ELEMENTS (Present in original, missing in new):")
            report_lines.append("-" * 80)
            
            for i, item in enumerate(missing, 1):
                elem_type = item['element_type']
                text = item['text_content']
                
                if text:
                    description = f"{elem_type} with text '{text}'"
                else:
                    description = elem_type
                
                report_lines.append(f"{i}. {description.capitalize()}")
                report_lines.append(f"   Location: ({item['location']['x']}, {item['location']['y']})")
            
            report_lines.append("")
        
        if added:
            report_lines.append("NEW ELEMENTS (Not in original, added in new):")
            report_lines.append("-" * 80)
            
            for i, item in enumerate(added, 1):
                elem_type = item['element_type']
                text = item['text_content']
                
                if text:
                    description = f"{elem_type} with text '{text}'"
                else:
                    description = elem_type
                
                report_lines.append(f"{i}. {description.capitalize()}")
                report_lines.append(f"   Location: ({item['location']['x']}, {item['location']['y']})")
            
            report_lines.append("")
        
        if changed:
            report_lines.append("CHANGED ELEMENTS:")
            report_lines.append("-" * 80)
            
            for i, item in enumerate(changed, 1):
                elem_type = item['element_type']
                old_text = item['element'].get('text_content', '')
                new_text = item['matched_element'].get('text_content', '')
                
                if old_text and new_text:
                    report_lines.append(f"{i}. {elem_type.capitalize()} text changed:")
                    report_lines.append(f"   From: '{old_text}'")
                    report_lines.append(f"   To:   '{new_text}'")
                else:
                    report_lines.append(f"{i}. {elem_type.capitalize()} was modified")
            
            report_lines.append("")
        
        report_lines.append("=" * 80)
        report_lines.append("SUMMARY")
        report_lines.append("=" * 80)
        report_lines.append(f"Missing elements: {len(missing)}")
        report_lines.append(f"New elements:     {len(added)}")
        report_lines.append(f"Changed elements: {len(changed)}")
        report_lines.append("")
        
        if missing:
            report_lines.append("KEY FINDING:")
            report_lines.append("-" * 80)
            
            for item in missing[:5]:
                elem_type = item['element_type']
                text = item['text_content']
                
                if text:
                    report_lines.append(f"In the first image, a {elem_type} '{text}' was present.")
                    report_lines.append(f"In the second image, this {elem_type} is MISSING.")
                else:
                    report_lines.append(f"In the first image, a {elem_type} was present.")
                    report_lines.append(f"In the second image, this {elem_type} is MISSING.")
                
                report_lines.append("")
        
        report_lines.append("=" * 80)
        
        return "\n".join(report_lines)
    
    def compare(self, img1_path, img2_path, output_dir='screenshot_diff_output'):
        if not os.path.exists(img1_path):
            raise FileNotFoundError(f"Image 1 not found: {img1_path}")
        if not os.path.exists(img2_path):
            raise FileNotFoundError(f"Image 2 not found: {img2_path}")
        
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        print("=" * 80)
        print("SEMANTIC SCREENSHOT COMPARISON")
        print("=" * 80)
        
        print(f"\n[1/4] Loading original image: {img1_path}")
        print(f"[2/4] Loading new image: {img2_path}")
        
        elements1, img1_shape = self.detect_elements_in_image(img1_path)
        elements2, img2_shape = self.detect_elements_in_image(img2_path)
        
        print(f"[3/4] Detected {len(elements1)} elements in original, {len(elements2)} elements in new")
        
        missing, added, changed = self.compare_elements(elements1, elements2, img1_shape, img2_shape)
        
        print(f"[4/4] Found {len(missing)} missing, {len(added)} new, {len(changed)} changed elements")
        
        report = self.generate_semantic_report(missing, added, changed, img1_path, img2_path)
        
        report_path = os.path.join(output_dir, f"comparison_report_{timestamp}.txt")
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        json_report = {
            'timestamp': datetime.now().isoformat(),
            'images': {
                'original': img1_path,
                'new': img2_path
            },
            'summary': {
                'missing_count': len(missing),
                'added_count': len(added),
                'changed_count': len(changed)
            },
            'missing': missing,
            'added': added,
            'changed': changed
        }
        
        json_path = os.path.join(output_dir, f"comparison_data_{timestamp}.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(json_report, f, indent=2)
        
        print("\n")
        print(report)
        
        print(f"\n✓ Saved text report: {report_path}")
        print(f"✓ Saved JSON data: {json_path}")
        print("\n✅ COMPARISON COMPLETE")
        
        return json_report


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python screenshot_comparator.py <image1_path> <image2_path>")
        print("Example: python screenshot_comparator.py original.png new.png")
        print("\nRequired dependencies:")
        print("  pip install opencv-python ultralytics pytesseract pillow numpy")
        print("  sudo apt install tesseract-ocr  # Linux")
        print("  brew install tesseract          # Mac")
        sys.exit(1)
    
    img1_path = sys.argv[1]
    img2_path = sys.argv[2]
    
    comparator = SemanticScreenshotComparator()
    result = comparator.compare(img1_path, img2_path)