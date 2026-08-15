import cv2
import mediapipe as mp
import pyautogui
import time

# ==========================================
# Initialize MediaPipe Hands
# ==========================================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ==========================================
# Start webcam
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

# ==========================================
# Scroll settings
# ==========================================

last_scroll_time = 0
scroll_delay = 0.5

gesture = "NO HAND"

print("==========================================")
print("       REAL-TIME GESTURE SCROLLING")
print("==========================================")
print("Open Palm  -> Scroll UP")
print("Closed Fist -> Scroll DOWN")
print("Q          -> Quit")
print("==========================================")


# ==========================================
# Function to detect Open Palm / Fist
# ==========================================

def detect_gesture(hand_landmarks):

    # Landmark IDs:
    #
    # Thumb:
    # 4 = thumb tip
    #
    # Index:
    # 8 = index finger tip
    # 6 = index finger PIP
    #
    # Middle:
    # 12 = middle finger tip
    # 10 = middle finger PIP
    #
    # Ring:
    # 16 = ring finger tip
    # 14 = ring finger PIP
    #
    # Pinky:
    # 20 = pinky tip
    # 18 = pinky PIP

    landmarks = hand_landmarks.landmark

    # --------------------------------------
    # Check fingers
    # --------------------------------------

    index_open = (
        landmarks[8].y < landmarks[6].y
    )

    middle_open = (
        landmarks[12].y < landmarks[10].y
    )

    ring_open = (
        landmarks[16].y < landmarks[14].y
    )

    pinky_open = (
        landmarks[20].y < landmarks[18].y
    )

    # --------------------------------------
    # Count open fingers
    # --------------------------------------

    open_fingers = sum([
        index_open,
        middle_open,
        ring_open,
        pinky_open
    ])

    # --------------------------------------
    # Gesture recognition
    # --------------------------------------

    if open_fingers >= 4:
        return "OPEN PALM"

    elif open_fingers <= 1:
        return "CLOSED FIST"

    else:
        return "OTHER"


# ==========================================
# Main Loop
# ==========================================

while True:

    # Read webcam frame
    success, frame = cap.read()

    if not success:
        print("Could not read webcam")
        break

    # Mirror webcam
    frame = cv2.flip(frame, 1)

    # --------------------------------------
    # Convert BGR -> RGB
    # --------------------------------------

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # --------------------------------------
    # Process hand
    # --------------------------------------

    results = hands.process(rgb_frame)

    gesture = "NO HAND"

    # --------------------------------------
    # Check if hand detected
    # --------------------------------------

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            # Draw hand landmarks
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # Detect gesture
            gesture = detect_gesture(
                hand_landmarks
            )

            # ----------------------------------
            # Perform scrolling
            # ----------------------------------

            current_time = time.time()

            if (
                current_time - last_scroll_time
                > scroll_delay
            ):

                if gesture == "OPEN PALM":

                    # Scroll UP
                    pyautogui.scroll(5)

                    print("Gesture: OPEN PALM -> SCROLL UP")

                    last_scroll_time = current_time

                elif gesture == "CLOSED FIST":

                    # Scroll DOWN
                    pyautogui.scroll(-5)

                    print("Gesture: CLOSED FIST -> SCROLL DOWN")

                    last_scroll_time = current_time

    # ==========================================
    # Display Gesture
    # ==========================================

    cv2.putText(
        frame,
        "Gesture: " + gesture,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 0),
        2
    )

    # ==========================================
    # Display Instructions
    # ==========================================

    cv2.putText(
        frame,
        "Open Palm = UP",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "Fist = DOWN",
        (20, 115),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "Press Q to quit",
        (20, 150),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # ==========================================
    # Show webcam
    # ==========================================

    cv2.imshow(
        "Gesture Scroll Controller",
        frame
    )

    # ==========================================
    # Keyboard
    # ==========================================

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break


# ==========================================
# Cleanup
# ==========================================

cap.release()

cv2.destroyAllWindows()

hands.close()

print("Program closed.")