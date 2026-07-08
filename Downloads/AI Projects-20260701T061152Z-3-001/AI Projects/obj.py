import cv2
import imutils

# Start webcam
cam = cv2.VideoCapture(0)

firstFrame = None
min_area = 500

while True:
    ret, frame = cam.read()

    if not ret:
        break

    status = "Normal"

    # Resize the frame
    frame = imutils.resize(frame, width=700)

    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Apply Gaussian Blur
    gray = cv2.GaussianBlur(gray, (21, 21), 0)

    # Capture first frame
    if firstFrame is None:
        firstFrame = gray
        continue

    # Find difference between first frame and current frame
    frameDiff = cv2.absdiff(firstFrame, gray)

    # Convert to binary image
    thresh = cv2.threshold(frameDiff, 25, 255, cv2.THRESH_BINARY)[1]

    # Remove noise
    thresh = cv2.dilate(thresh, None, iterations=2)

    # Find contours
    contours = cv2.findContours(
        thresh.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contours = imutils.grab_contours(contours)

    for contour in contours:

        if cv2.contourArea(contour) < min_area:
            continue

        (x, y, w, h) = cv2.boundingRect(contour)

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        status = "Moving Object Detected"

    # Display status
    if status == "Normal":
        color = (0, 255, 0)      # Green
    else:
        color = (0, 0, 0)      # Red

    cv2.putText(
        frame,
        status,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )

    cv2.imshow("Moving Object Detection", frame)
    #cv2.imshow("Threshold", thresh)
    #cv2.imshow("Frame Difference", frameDiff)

    key = cv2.waitKey(1) & 0xFF

    # Press Q to exit
    if key == ord('h'):
        break

cam.release()
cv2.destroyAllWindows()
