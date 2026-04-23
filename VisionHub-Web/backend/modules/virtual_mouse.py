import cv2
import numpy as np
from .base import BaseModule
from core.hand_tracking import HandDetector

class VirtualMouse(BaseModule):
    def __init__(self):
        super().__init__()
        self.detector = HandDetector(maxHands=1)
        self.wCam, self.hCam = 640, 480
        self.frameR = 100
        self.smoothening = 7
        self.plocX, self.plocY = 0, 0
        
    def process(self, frame):
        # We work on a standard resolution internally
        img = cv2.resize(frame, (self.wCam, self.hCam))
        img = cv2.flip(img, 1)
        
        img = self.detector.findHands(img)
        lmList, bbox = self.detector.findPosition(img)
        
        mouse_data = {
            "x": 0,
            "y": 0,
            "click": False,
            "mode": "none"
        }

        # Draw boundary
        cv2.rectangle(img, (self.frameR, self.frameR), (self.wCam - self.frameR, self.hCam - self.frameR),
                      (255, 0, 255), 2)

        if len(lmList) != 0:
            x1, y1 = lmList[8][1:] # Index
            fingers = self.detector.fingersUp()
            
            # Moving Mode: Only Index Finger
            if fingers[1] == 1 and fingers[2] == 0:
                # Interpolate to 0-1 range (relative to screen)
                # The frontend will map this 0-1 to window.innerWidth/Height
                rx = np.interp(x1, (self.frameR, self.wCam - self.frameR), (0, 1))
                ry = np.interp(y1, (self.frameR, self.hCam - self.frameR), (0, 1))
                
                # Smoothen
                clocX = self.plocX + (rx - self.plocX) / self.smoothening
                clocY = self.plocY + (ry - self.plocY) / self.smoothening
                
                mouse_data["x"] = float(clocX)
                mouse_data["y"] = float(clocY)
                mouse_data["mode"] = "move"
                
                self.plocX, self.plocY = clocX, clocY
                cv2.circle(img, (x1, y1), 15, (255, 0, 255), cv2.FILLED)

            # Clicking Mode: Both Index and Middle
            elif fingers[1] == 1 and fingers[2] == 1:
                length, img, lineInfo = self.detector.findDistance(8, 12, img)
                if length < 40:
                    cv2.circle(img, (lineInfo[4], lineInfo[5]), 15, (0, 255, 0), cv2.FILLED)
                    mouse_data["click"] = True
                    mouse_data["mode"] = "click"
                else:
                    # Still move cursor even if not clicking
                    rx = np.interp(x1, (self.frameR, self.wCam - self.frameR), (0, 1))
                    ry = np.interp(y1, (self.frameR, self.hCam - self.frameR), (0, 1))
                    mouse_data["x"] = float(rx)
                    mouse_data["y"] = float(ry)
                    mouse_data["mode"] = "hover"

        return img, mouse_data
