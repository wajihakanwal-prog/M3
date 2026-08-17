import numpy as np
import cv2
import math
import time
import HandTrackingModule as htm

cap = cv2.VideoCapture(0)
cap.set(3, 640)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    lower_skin=np.array([0,20,70],dtype=np.uint8)
    upper_skin=np.array([20,255,255],dtype=np.uint8)
    mask=cv2.inRange(hsv,lower_skin,upper_skin)
    result=cv2.bitwise_and(frame,frame,mask=mask)
    cv2.imshow("frame",frame)
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c=max(contours,key=cv2.contourArea)
        x,y,w,h=cv2.boundingRect(c)
        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)
        center_x=int(x+w/2)
        center_y=int(y+h/2)
        cv2.circle(frame,(center_x,center_y),2,(0,0,255),2)
    cv2.imshow("original frame",frame)
    cv2.imshow("filtered frame ",result)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    cap.release()
    cv2.destroyAllWindows()