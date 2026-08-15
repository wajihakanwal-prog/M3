import cv2,mediapipe as mp, numpy as np
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

import screen_brightness_control as sbc

import time

mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands
hands=mp_hands.mp_hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
TH, IX=mp_hands.HandLandmark.THUMB_TIP, mp_hands.HandLandmark.INDEX_FINGER_TIP
try:
    dev=AudioUtilities.GetDefaultOutputDevice() if hasattr(AudioUtilities, "GetDefaultOutputDevice") else AudioUtilities.GetSpeakers()
    interface=dev.EndpointVolume.QueryInterface(IAudioEndpointVolume)
    minv,maxv=interface.GetVolumeRange()[:2]
except Exception as e:
    print(e);exit()

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    exit()
WIN="HAnd control gesture :";cv2.namedWindow(WIN,cv2.WINDOW_NORMAL)
while True:
    ok, img = cap.read()
    if not ok:
        print("Cannot read frame (stream end?). Exiting ...")
        break
    img = cv2.flip(img, 1); h ,w = img.shape[:2]
    res=hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if res.multi_hand_landmarks and res.multi_handedness:
        for i, hand  in enumerate(res.multi_hand_landmarks):
            label=res.multi_handedness[i].classification[0].label
            mp_drawing.draw_landmarks(img, hand, mp_hands.HAND_CONNECTIONS)
            lm = hand.landmark
            tp=(int(lm[TH].x*w),int(lm[TH].y*h));ip=(int(lm[IP].x*w),int(lm[IP].y*h))
            cv2.circle(img, tp, 10, (0, 0, 255), -1)
            cv2.circle(img, ip, 10, (0, 0, 255), -1)
            cv2.line(img, tp, ip, (0, 0, 255), 3)
            dist =float(np.hypot(ip[0]-tp[0],ip[1]-tp[1]))
            if label=="Left":
                v=np.interp(dist, [30, 210], [minv, maxv])
                try:interface.SetMasterVolume(v, None)
                except Exception as e :print(f"volume error {e}")
                bar = int(np.interp(dist,[30,300],[400,150]));pct = int(np.interp(dist,[30,300],[0,100]))   

                cv2.rectangle(img, (50, 150), (50+bar, 400), (255, 0, 0), -1)
                cv2.rectangle(img, (50, 150), (50+bar, 400), (255, 0, 0), 2)
                cv2.putText(img, f"{pct}%", (50, 125), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            elif label=="Right":
                v=np.interp(dist, [30, 210], [minv, maxv])
                try:sbc.set_brightness(v)   
                except Exception as e :print(f"Brightness error {e}")
                bar=int(np.interp(dist,[30,300],[400,150]));pct=int(np.interp(dist,[30,300],[0,100]))
                cv2.rectangle(img, (950, 150), (950-bar, 400), (0, 255, 0), -1)
                cv2.rectangle(img, (950, 150), (950-bar, 400), (0, 255, 0), 2)
                cv2.putText(img, f"{pct}%", (950-bar-25, 125), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.imshow(WIN,img)
                k=cv2.waitKey(1) & 0xFF
                if k==27:break  
                try:
                    if dist<30:print("Volume up")
                    elif dist>210:print("Volume down")
                except Exception as e :print(f"Volume error {e}")
                cap.release();cv2.destroyAllWindows()

          
