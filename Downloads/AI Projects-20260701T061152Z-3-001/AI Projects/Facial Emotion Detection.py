from facial_emotion_recognition import EmotionRecognition
import cv2

# Load emotion recognition model
er = EmotionRecognition(device='cpu')

# Open webcam
cam = cv2.VideoCapture(0)   # Use 0 for default webcam, 1 if external camera

if not cam.isOpened():
    print("Error: Could not open camera.")
    exit()

while True:
    success, frame = cam.read()

    if not success:
        print("Failed to capture frame.")
        break

    # Detect emotions
    frame = er.recognise_emotion(frame, return_type='BGR')

    # Show output
    cv2.imshow("Emotion Detection", frame)

    # Press ESC to exit
    key = cv2.waitKey(1) & 0xFF
    if key == ord('s'):
        break

cam.release()
cv2.destroyAllWindows()
