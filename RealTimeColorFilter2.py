import cv2
import numpy as np
import mediapipe as mp
import time
import math
import os

cap = cv2.VideoCapture(0)

def apply_filter(image, ftype):
    if ftype == "RED":
        return cv2.applyColorMap(image, cv2.COLORMAP_RAINBOW)
    elif ftype == "GREEN":
        return cv2.applyColorMap(image, cv2.COLORMAP_OCEAN)
    elif ftype == "BLUE":
        return cv2.applyColorMap(image, cv2.COLORMAP_JET)
    elif ftype == "YELLOW":
        return cv2.applyColorMap(image, cv2.COLORMAP_HSV)
    elif ftype == "sobel":
        return cv2.applyColorMap(image, cv2.COLORMAP_HOT)
    elif ftype == "sobel2":
        return cv2.applyColorMap(image, cv2.COLORMAP_WINTER)
    elif ftype == "canny":
        return cv2.applyColorMap(image, cv2.COLORMAP_SUMMER)
    elif ftype == "sepia":
        return cv2.applyColorMap(image, cv2.COLORMAP_PINK)
    elif ftype == "cartoon":
        return cv2.applyColorMap(image, cv2.COLORMAP_AUTUMN)
    elif ftype == "negative":
        return cv2.applyColorMap(image, cv2.COLORMAP_COOL)
    return image

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    ftype="original"
    print("Press 'q' to quit, r=Red, g=GREEN ,b=BLUE, y=YELLOW, s=sobel, c=canny, n=negative, ca=cartoon, se=sepia, s2=sobel2")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame")
            break
        frame = cv2.resize(frame, (640, 480))
        frame = apply_filter(frame, ftype)
        cv2.imshow("Real Time Color Filter", frame)
        key = cv2.waitKey(1)
        if key == ord("q"):
            break
        elif key == ord("r"):
            ftype = "red"
        elif key == ord("g"):
            ftype = "green"
        elif key == ord("b"):
            ftype = "blue"
        elif key == ord("y"):
            ftype = "yellow"
        elif key == ord("s"):
            ftype = "sobel"
        elif key == ord("c"):
            ftype = "canny"
        elif key == ord("n"):
            ftype = "negative"
    cap.release()
    cv2.destroyAllWindows()
    if __name__=="__main__":
      main()

        




