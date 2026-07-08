import urllib.request
import cv2
import numpy as np
import imutils

# Replace with your phone's IP address
url = "http://100.85.123.73:8080/shot.jpg"

while True:
    try:
        imgPath = urllib.request.urlopen(url)
        imgNp = np.array(bytearray(imgPath.read()), dtype=np.uint8)
        frame = cv2.imdecode(imgNp, cv2.IMREAD_COLOR)

        if frame is None:
            print("Failed to receive image.")
            continue

        # Rotate to portrait
        frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

        # Resize
        frame = imutils.resize(frame, height=800,width=600)

        cv2.imshow("IP Webcam", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    except Exception as e:
        print("Error:", e)
        break

cv2.destroyAllWindows()
