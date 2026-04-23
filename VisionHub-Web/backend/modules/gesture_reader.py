import cv2
import numpy as np
import math
import os
from .base import BaseModule
from core.hand_tracking import HandDetector
from cvzone.ClassificationModule import Classifier

class GestureReader(BaseModule):
    def __init__(self):
        super().__init__()
        # Use our unified HandDetector instead of CVZone's for consistency
        self.detector = HandDetector(detectionCon=0.6, maxHands=1)
        
        # Load classification model
        model_path = r'c:\Users\gauta\Downloads\VisionHub-main\VisionHub-main\Module1\Model\keras_model.h5'
        labels_path = r'c:\Users\gauta\Downloads\VisionHub-main\VisionHub-main\Module1\Model\labels.txt'
        
        if os.path.exists(model_path):
            self.classifier = Classifier(model_path, labels_path)
        else:
            self.classifier = None
            print(f"Warning: Gesture model not found at {model_path}")

        self.offset = 20
        self.imgSize = 300
        self.labels = ["A","B","C","D","E","F","G","H","I","J","K","L","M","N","O","P","Q","R","S","T","U","V","W","X","Y"]
        self.frame_count = 0
        self.last_data = {"prediction": "", "index": -1}

    def process(self, frame):
        self.frame_count += 1
        img = cv2.flip(frame, 1)
        
        img = self.detector.findHands(img, draw=True)
        
        # Only do heavy gesture reading every 2 frames to save CPU
        if self.frame_count % 2 != 0:
            return img, self.last_data
            
        lmList, bbox = self.detector.findPosition(img, draw=False)
        data = {"prediction": "", "index": -1}

        if lmList and self.classifier:
            x, y, x2, y2 = bbox
            w, h = x2 - x, y2 - y
            
            imgWhite = np.ones((self.imgSize, self.imgSize, 3), np.uint8) * 255
            
            # Crop with bounds check
            y1_crop, y2_crop = max(0, y - self.offset), min(img.shape[0], y + h + self.offset)
            x1_crop, x2_crop = max(0, x - self.offset), min(img.shape[1], x + w + self.offset)
            imgCrop = img[y1_crop:y2_crop, x1_crop:x2_crop]

            if imgCrop.size != 0:
                aspectRatio = h / w
                try:
                    if aspectRatio > 1:
                        k = self.imgSize / h
                        wCal = math.ceil(k * w)
                        imgResize = cv2.resize(imgCrop, (wCal, self.imgSize))
                        wGap = math.ceil((self.imgSize - wCal) / 2)
                        imgWhite[:, wGap:wCal + wGap] = imgResize
                    else:
                        k = self.imgSize / w
                        hCal = math.ceil(k * h)
                        imgResize = cv2.resize(imgCrop, (self.imgSize, hCal))
                        hGap = math.ceil((self.imgSize - hCal) / 2)
                        imgWhite[hGap:hCal + hGap, :] = imgResize
                    
                    prediction, index = self.classifier.getPrediction(imgWhite, draw=False)
                    data["prediction"] = self.labels[index]
                    data["index"] = int(index)
                    
                    # Draw on the flipped image
                    cv2.rectangle(img, (x - self.offset, y - self.offset - 50), 
                                  (x - self.offset + 90, y - self.offset), (255, 0, 255), cv2.FILLED)
                    cv2.putText(img, self.labels[index], (x, y - 27), 
                                cv2.FONT_HERSHEY_COMPLEX, 1.7, (255, 255, 255), 2)
                    cv2.rectangle(img, (x - self.offset, y - self.offset), 
                                  (x2 + self.offset, y2 + self.offset), (255, 0, 255), 4)
                except Exception as e:
                    print(f"Error in classification: {e}")

        self.last_data = data
        return img, data
