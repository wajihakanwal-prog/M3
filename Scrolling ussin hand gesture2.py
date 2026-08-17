import cv2 , time, pyautogui
import mediapipe as mp
mp_hands=mp.solutions.hands
hands=mp_hands.Hands(max_num_hands=1,min_detection_confidence=0.7)
mp_draw=mp.solutions.drawing_utils

SCROLL_SPEED=300
SCROLL_DELAY=1
CAM_WIDTH,CAM_HEIGHT=640,480

def detect_gesture(landmarks,handedness):
    finger=[]
    tips=[mp_hands.HandLandmark.THUMB_TIP,mp_hands.HandLandmark.INDEX_FINGER_TIP,mp_hands.HandLandmark.MIDDLE_FINGER_TIP,mp_hands.HandLandmark.RING_FINGER_TIP,mp_hands.HandLandmark.PINKY_TIP]
    for tip in tips:
        if landmarks[tip].y<landmarks[mp_hands.HandLandmark.WRIST].y:
            finger.append(1)
        else:
            finger.append(0)
    thumb_tip=landmarks.landmarks[mp_hands.HandLandmark.THUMB_TIP]
    thumb_ip=landmarks.landmarks[mp_hands.HandLandmark.THUMB_IP]
    if handedness=='Right' and thumb_tip.x<thumb_ip.x:
        finger[0]=1
    else:
        finger[0]=0
    return "scroll_up" if sum (finger)==5 else "scroll_down"
cap=cv2.VedioCapture(0)
cap.set(3,CAM_WIDTH)
cap.set(4,CAM_HEIGHT)
last_scroll=p_time=0
while True:
    success,img=cap.read()
    img_rgb=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    results=hands.process(img_rgb)
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            handedness=results.multi_handedness[0].classification[0].label
    fps=1/(time.time()-p_time)
    p_time=time.time()
    cv2.putText(img,str(int(fps)),(10,70),cv2.FONT_HERSHEY_PLAIN,3,(255,0,255),3)
    cv2.imshow("Image",img)
    cv2.waitKey(1)
def scroll_up_or_down(landmarks,handedness):
    finger=[]
    tips=[4,8,12,16,20]
    for hand, handedness_info in zip(results.multi_hand_landmarks, results.multi_handedness):
            handedness = handedness_info.classification[0].label
            gesture = detect_gesture(hand, handedness)
            mp_drawing.draw_landmarks(img, hand, mp_hands.HAND_CONNECTIONS)

            if (time.time() - last_scroll) > SCROLL_DELAY:
                if gesture == "scroll_up": pyautogui.scroll(SCROLL_SPEED)
                elif gesture == "scroll_down": pyautogui.scroll(-SCROLL_SPEED)
                last_scroll = time.time()
while True:
    success,img=cap.read()
    img=cv2.flip(img,1)
    img_rgb=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    results=hands.process(img_rgb)
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            handedness=results.multi_handedness[0].classification[0].label
            scroll_up_or_down(hand_landmarks,handedness)
    cv2.imshow("Image",img)

cap.release()
cv2.destroyAllWindows()


