import easyocr
import cv2
import numpy as np
import os
import torch

IMAGE_PATH = 'test_image.jpg'

if not os.path.exists(IMAGE_PATH):
    dummy_img = np.zeros((500, 1000, 3), dtype=np.uint8)
    
    cv2.putText(dummy_img, 'COMPLEX OCR DEMO', (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 
                2.5, (255, 255, 255), 4, cv2.LINE_AA)
    cv2.putText(dummy_img, 'LOCAL RUN SUCCESS', (70, 250), cv2.FONT_HERSHEY_SIMPLEX, 
                1.5, (0, 255, 0), 3, cv2.LINE_AA)
    cv2.putText(dummy_img, 'DIGITAL IMAGE PROCESSING PROJECT', (30, 400), cv2.FONT_HERSHEY_SIMPLEX, 
                1.2, (255, 0, 255), 2, cv2.LINE_AA)
    
    cv2.imwrite(IMAGE_PATH, dummy_img)

if torch.cuda.is_available():
    print("CUDA is available. Using GPU for faster processing.")
    
reader = easyocr.Reader(['en']) 

img = cv2.imread(IMAGE_PATH)

results = reader.readtext(img)

img_display = np.copy(img)

if not results:
    print("No text detected in the image.")
else:
    for (bbox, text, conf) in results:
        print(f"Detected Text: '{text}' (Confidence: {conf:.4f})")
        
        (top_left, top_right, bottom_right, bottom_left) = np.array(bbox).astype(int)
        
        cv2.rectangle(img_display, tuple(top_left), tuple(bottom_right), (0, 255, 0), 3)
        
        confidence_text = f"{text} ({conf:.2f})"
        
        text_origin = (top_left[0], top_left[1] - 10)
        
        cv2.putText(img_display, confidence_text, text_origin, cv2.FONT_HERSHEY_SIMPLEX, 
                    0.7, (255, 0, 0), 2)

cv2.imwrite('ocr_output_result.jpg', img_display)

print("Output image saved and display window launched.")
cv2.imshow("OCR Result - Enhanced Display", img_display)
cv2.waitKey(0)
cv2.destroyAllWindows()