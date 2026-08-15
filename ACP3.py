import cv2
import numpy as np
import math

# ---------------------------------------
# Start webcam
# ---------------------------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Cannot open webcam")
    exit()

# ---------------------------------------
# Shape properties
# ---------------------------------------
circle_x = 320
circle_y = 240
circle_radius = 40

# ---------------------------------------
# Create window
# ---------------------------------------
cv2.namedWindow("Gesture Control")

print("======================================")
print("       HAND GESTURE CONTROL")
print("======================================")
print("Gestures:")
print("Open Hand  -> Move Circle")
print("Fist       -> Stop Circle")
print("Press Q    -> Quit")
print("======================================")


while True:

    # ---------------------------------------
    # Capture frame
    # ---------------------------------------
    ret, frame = cap.read()

    if not ret:
        print("Error: Cannot read webcam")
        break

    # Mirror image
    frame = cv2.flip(frame, 1)

    # ---------------------------------------
    # Resize
    # ---------------------------------------
    frame = cv2.resize(frame, (640, 480))

    # ---------------------------------------
    # Convert BGR to HSV
    # ---------------------------------------
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # ---------------------------------------
    # Skin color range
    # ---------------------------------------
    lower_skin = np.array([0, 20, 70])
    upper_skin = np.array([20, 255, 255])

    # Create mask
    mask = cv2.inRange(
        hsv,
        lower_skin,
        upper_skin
    )

    # ---------------------------------------
    # Remove noise
    # ---------------------------------------
    kernel = np.ones((5, 5), np.uint8)

    mask = cv2.GaussianBlur(
        mask,
        (5, 5),
        0
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    # ---------------------------------------
    # Find contours
    # ---------------------------------------
    contours, hierarchy = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    gesture = "No Hand Detected"

    if len(contours) > 0:

        # Find largest contour
        hand_contour = max(
            contours,
            key=cv2.contourArea
        )

        area = cv2.contourArea(hand_contour)

        # Ignore very small objects
        if area > 3000:

            # ---------------------------------------
            # Draw hand contour
            # ---------------------------------------
            cv2.drawContours(
                frame,
                [hand_contour],
                -1,
                (0, 255, 0),
                2
            )

            # ---------------------------------------
            # Find bounding rectangle
            # ---------------------------------------
            x, y, w, h = cv2.boundingRect(
                hand_contour
            )

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (255, 0, 0),
                2
            )

            # ---------------------------------------
            # Calculate center of hand
            # ---------------------------------------
            moments = cv2.moments(
                hand_contour
            )

            if moments["m00"] != 0:

                cx = int(
                    moments["m10"] /
                    moments["m00"]
                )

                cy = int(
                    moments["m01"] /
                    moments["m00"]
                )

                # Draw center
                cv2.circle(
                    frame,
                    (cx, cy),
                    8,
                    (0, 0, 255),
                    -1
                )

                # ---------------------------------------
                # Convex hull
                # ---------------------------------------
                hull = cv2.convexHull(
                    hand_contour
                )

                cv2.drawContours(
                    frame,
                    [hull],
                    -1,
                    (255, 255, 0),
                    2
                )

                # ---------------------------------------
                # Calculate hull area
                # ---------------------------------------
                hull_area = cv2.contourArea(hull)

                # ---------------------------------------
                # Solidity
                # ---------------------------------------
                if hull_area > 0:

                    solidity = area / hull_area

                else:
                    solidity = 1

                # ---------------------------------------
                # Gesture recognition
                # ---------------------------------------

                # Open hand usually has a larger
                # difference between contour and hull.
                if solidity < 0.80:

                    gesture = "OPEN HAND"

                    # Move circle to hand center
                    circle_x = cx
                    circle_y = cy

                else:

                    gesture = "FIST"

            # ---------------------------------------
            # Display hand area
            # ---------------------------------------
            cv2.putText(
                frame,
                "Area: " + str(int(area)),
                (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

    # ---------------------------------------
    # Draw interactive circle
    # ---------------------------------------
    cv2.circle(
        frame,
        (circle_x, circle_y),
        circle_radius,
        (0, 255, 255),
        -1
    )

    # Circle border
    cv2.circle(
        frame,
        (circle_x, circle_y),
        circle_radius,
        (255, 255, 255),
        3
    )

    # ---------------------------------------
    # Display gesture
    # ---------------------------------------
    cv2.putText(
        frame,
        "Gesture: " + gesture,
        (10, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    # ---------------------------------------
    # Instructions
    # ---------------------------------------
    cv2.putText(
        frame,
        "Open Hand = Move | Fist = Stop | Q = Quit",
        (10, 450),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    # ---------------------------------------
    # Show mask in separate window
    # ---------------------------------------
    cv2.imshow(
        "Skin Mask",
        mask
    )

    # Show original/processed frame
    cv2.imshow(
        "Gesture Control",
        frame
    )

    # ---------------------------------------
    # Keyboard
    # ---------------------------------------
    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break


# ---------------------------------------
# Release resources
# ---------------------------------------
cap.release()
cv2.destroyAllWindows()