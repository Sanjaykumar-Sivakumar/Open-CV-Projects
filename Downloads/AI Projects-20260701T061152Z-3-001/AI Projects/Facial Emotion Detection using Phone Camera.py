from facial_emotion_recognition import EmotionRecognition
import urllib.request
import cv2
import numpy as np
import imutils

# Load emotion recognition model
er = EmotionRecognition(device='cpu')

# Replace with your phone's IP address
url = "http://100.84.175.232:8080/shot.jpg"

while True:
    try:
        # Read image from phone
        imgPath = urllib.request.urlopen(url)
        imgNp = np.array(bytearray(imgPath.read()), dtype=np.uint8)
        frame = cv2.imdecode(imgNp, -1)

        if frame is None:
            continue

        # Detect emotion
        frame = er.recognise_emotion(frame, return_type='BGR')
        frame = cv2.convertScaleAbs(frame, alpha=1.3, beta=40)

        # Rotate for portrait view
        #frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

        # If front camera is mirrored, uncomment the next line
        # frame = cv2.flip(frame, 1)

        # Resize
        frame = imutils.resize(frame, width=450)

        # Show output
        cv2.imshow("Emotion Detection", frame)

        # Press 's' to stop
        if cv2.waitKey(1) & 0xFF == ord('s'):
            break

    except Exception as e:
        print("Error:", e)
        break

cv2.destroyAllWindows()
