import cv2
import numpy as np

class BaseModule:
    def __init__(self):
        pass

    def process(self, frame):
        """
        Takes a frame (numpy array) and returns:
        - processed_frame: image with overlays
        - data: any metadata (coords, labels, etc.)
        """
        return frame, {}

    def reset(self):
        pass
