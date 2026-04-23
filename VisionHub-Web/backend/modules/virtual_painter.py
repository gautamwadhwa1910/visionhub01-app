import cv2
import numpy as np
import os
from .base import BaseModule
from core.hand_tracking import HandDetector

class VirtualPainter(BaseModule):
    def __init__(self):
        super().__init__()
        self.detector = HandDetector(detectionCon=0.4, maxHands=1)
        self.brushThickness = 15
        self.eraserThickness = 50
        self.drawColor = (255, 0, 255)
        self.xp, self.yp = 0, 0
        self.imgCanvas = None
        
        # Load headers
        self.header_folder = r'c:\Users\gauta\Downloads\VisionHub-main\VisionHub-main\Module3\Header'
        self.overlayList = []
        if os.path.exists(self.header_folder):
            files = os.listdir(self.header_folder)
            for path in sorted(files):
                img = cv2.imread(os.path.join(self.header_folder, path))
                if img is not None:
                    self.overlayList.append(cv2.resize(img, (1280, 125)))
        
        if self.overlayList:
            self.header = self.overlayList[0]
        else:
            self.header = np.zeros((125, 1280, 3), np.uint8)
            cv2.putText(self.header, "Header Missing", (500, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    def process(self, frame):
        # Resize to standard 1280x720 for drawing consistency if needed
        h, w, _ = frame.shape
        if w != 1280 or h != 720:
            img = cv2.resize(frame, (1280, 720))
        else:
            img = frame.copy()

        if self.imgCanvas is None:
            self.imgCanvas = np.zeros_like(img)

        img = cv2.flip(img, 1)
        img = self.detector.findHands(img, draw=True)
        lmList, bbox = self.detector.findPosition(img, draw=False)

        if len(lmList) != 0:
            x1, y1 = lmList[8][1:] # Index
            x2, y2 = lmList[12][1:] # Middle

            fingers = self.detector.fingersUp()

            # Selection Mode - Two fingers up
            if fingers[1] and fingers[2]:
                self.xp, self.yp = 0, 0
                if y1 < 125:
                    if 250 < x1 < 450:
                        self.header = self.overlayList[0] if len(self.overlayList) > 0 else self.header
                        self.drawColor = (255, 0, 255)
                    elif 550 < x1 < 750:
                        self.header = self.overlayList[1] if len(self.overlayList) > 1 else self.header
                        self.drawColor = (255, 0, 0)
                    elif 800 < x1 < 950:
                        self.header = self.overlayList[2] if len(self.overlayList) > 2 else self.header
                        self.drawColor = (0, 255, 0)
                    elif 1050 < x1 < 1200:
                        self.header = self.overlayList[3] if len(self.overlayList) > 3 else self.header
                        self.drawColor = (0, 0, 0)
                cv2.rectangle(img, (x1, y1 - 25), (x2, y2 + 25), self.drawColor, cv2.FILLED)

            # Drawing Mode - Index up
            elif fingers[1] and not fingers[2]:
                cv2.circle(img, (x1, y1), 15, self.drawColor, cv2.FILLED)
                if self.xp == 0 and self.yp == 0:
                    self.xp, self.yp = x1, y1

                if self.drawColor == (0, 0, 0): # Eraser
                    cv2.line(img, (self.xp, self.yp), (x1, y1), self.drawColor, self.eraserThickness)
                    cv2.line(self.imgCanvas, (self.xp, self.yp), (x1, y1), self.drawColor, self.eraserThickness)
                else:
                    cv2.line(img, (self.xp, self.yp), (x1, y1), self.drawColor, self.brushThickness)
                    cv2.line(self.imgCanvas, (self.xp, self.yp), (x1, y1), self.drawColor, self.brushThickness)
                self.xp, self.yp = x1, y1
            else:
                self.xp, self.yp = 0, 0

        # Merge
        imgGray = cv2.cvtColor(self.imgCanvas, cv2.COLOR_BGR2GRAY)
        _, imgInv = cv2.threshold(imgGray, 50, 255, cv2.THRESH_BINARY_INV)
        imgInv = cv2.cvtColor(imgInv, cv2.COLOR_GRAY2BGR)
        img = cv2.bitwise_and(img, imgInv)
        img = cv2.bitwise_or(img, self.imgCanvas)
        
        # Overlay header
        img[0:125, 0:1280] = self.header
        
        return img, {"color": self.drawColor}

    def reset(self):
        self.imgCanvas = None
        self.xp, self.yp = 0, 0
