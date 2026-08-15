import cv2 , time , numpy as np
import mediapipe as mp
import HandTrackingModule as htm
import math

H=mp.solutions.hands
TIP=H.HandLandmark
ids={
    "thumb":TIP.THUMB_TIP,
    "index":TIP.INDEX_FINGER_TIP,
    "middle":TIP.MIDDLE_FINGER_TIP,
    "ring":TIP.RING_FINGER_TIP,
    "pinky":TIP.PINKY_TIP
}

hands=H.Hands(min_detection_confidence=0.7,min_tracking_confidence=0.7)
draw=mp.solutions.drawing_utils
pairs={"middle":("SEPIA","NEGATIVE"),"ring":("BLUR","GLITCH"),"pinky":("EDGE","CARTOON")}
st={k:0 for k in pairs}; cur="SEPIA"
DEB, CAP, TT ,TP=0.6, 1.2,30,20
la = lc= 0;pinch_on = False
MAIN,POP="Gesture Control","captured(Esc/ close to resume)"
paused = False; freeze=None
SEPIA_M=np.array([[[ 0.272,  0.534,  0.131]],[0.349,0.686,0.168],[0.393,0.769,0.189]])
def apply(img,mode):
    if mode=="SEPIA":
        return np.clip(cv2.transform(img,SEPIA_M),(0,255)).astype(np.unit8)
    elif mode=="NEGATIVE":
        return cv2.bitwise_not(img)
    elif mode=="BLUR":
        return cv2.GaussianBlur(img,(7,7),cv2.BORDER_DEFAULT)
    elif mode=="EDGE":
        return cv2.Canny(img,100,200)
    elif mode=="CARTOON":
        return cv2.stylization(img,10,60)
    elif mode=="GLITCH":
        return cv2.bitwise_not(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY))
cap=cv2.VideoCapture(0)
if not cap.isOpened():
    print("Camera not found")
    exit()
while True:
    success, img = cap.read()
    if not success:
        print("Camera not found")
        exit()
    if  paused:
        cv2.imshow(MAIN,img)
        k=cv2.waitKey(1)
        if k==27:
            paused=False
            continue
        if  k==ord('c'):
            cv2.imwrite("captured.jpg",img)
            continue
        try :
            if cv2.getWindowProperty(POP,cv2.WND_PROP_VISIBLE)<=0:
                paused=False
                continue
        except:
            pass
    else:
        cv2.imshow(MAIN,img)
        k=cv2.waitKey(1)
        if k==27:
            break
        if k==ord('p'):
            paused=True
            continue
        if k==ord('c'):
            cv2.imwrite("captured.jpg",img)
            continue
        try:
            if cv2.getWindowProperty(POP,cv2.WND_PROP_VISIBLE)<=0:
                paused=False
                continue
        except:
            pass
cap.release()
cv2.destroyAllWindows()
def apply(img,mode): 
    if mode==0:
        return img
    elif mode==1:
        return cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    elif mode==2:
        return cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
    elif mode==3:
        return cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    elif mode==4:
        return cv2.cvtColor(img,cv2.COLOR_BGR2LAB)
    elif mode==5:
        return cv2.cvtColor(img,cv2.COLOR_BGR2LUV)
    elif mode==6:
        return cv2.cvtColor(img,cv2.COLOR_BGR2YUV)
            

       





