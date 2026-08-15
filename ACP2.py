import cv2
import numpy as np

# Start webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

# Current processing mode
mode = "normal"

print("======================================")
print(" Real-Time Image Processing")
print("======================================")
print("Keyboard Controls:")
print("0 - Normal")
print("1 - Grayscale")
print("2 - Red Filter")
print("3 - Green Filter")
print("4 - Blue Filter")
print("5 - Canny Edge Detection")
print("6 - Sobel Edge Detection")
print("7 - Laplacian Edge Detection")
print("q - Quit")
print("======================================")

while True:

    # Read frame from webcam
    ret, frame = cap.read()

    if not ret:
        print("Error: Could not read frame")
        break

    # Flip frame horizontally for mirror effect
    frame = cv2.flip(frame, 1)

    # Convert BGR to RGB
    b, g, r = cv2.split(frame)

    # -------------------------------
    # Apply selected processing
    # -------------------------------

    if mode == "normal":
        output = frame.copy()

    elif mode == "grayscale":
        output = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    elif mode == "red":
        output = np.zeros_like(frame)
        output[:, :, 2] = r

    elif mode == "green":
        output = np.zeros_like(frame)
        output[:, :, 1] = g

    elif mode == "blue":
        output = np.zeros_like(frame)
        output[:, :, 0] = b

    elif mode == "canny":
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        output = cv2.Canny(
            gray,
            100,
            200
        )

    elif mode == "sobel":
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        sobel_x = cv2.Sobel(
            gray,
            cv2.CV_64F,
            1,
            0,
            ksize=3
        )

        sobel_y = cv2.Sobel(
            gray,
            cv2.CV_64F,
            0,
            1,
            ksize=3
        )

        # Calculate magnitude
        magnitude = cv2.magnitude(
            np.float32(np.abs(sobel_x)),
            np.float32(np.abs(sobel_y))
        )

        output = cv2.convertScaleAbs(magnitude)

    elif mode == "laplacian":
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        laplacian = cv2.Laplacian(
            gray,
            cv2.CV_64F
        )

        output = cv2.convertScaleAbs(laplacian)

    # -------------------------------
    # Display mode name
    # -------------------------------

    cv2.putText(
        output,
        "Mode: " + mode.upper(),
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        255 if len(output.shape) == 2 else (0, 255, 255),
        2
    )

    # Display result
    cv2.imshow(
        "Real-Time Image Processing",
        output
    )

    # -------------------------------
    # Keyboard controls
    # -------------------------------

    key = cv2.waitKey(1) & 0xFF

    if key == ord('0'):
        mode = "normal"

    elif key == ord('1'):
        mode = "grayscale"

    elif key == ord('2'):
        mode = "red"

    elif key == ord('3'):
        mode = "green"

    elif key == ord('4'):
        mode = "blue"

    elif key == ord('5'):
        mode = "canny"

    elif key == ord('6'):
        mode = "sobel"

    elif key == ord('7'):
        mode = "laplacian"

    elif key == ord('q'):
        break


# Release webcam
cap.release()

# Close all windows
cv2.destroyAllWindows()