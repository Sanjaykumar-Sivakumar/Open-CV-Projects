import cv2
import os

# Haar Cascade XML file
haar_file = 'haarcascade_frontalface_default.xml'

# Dataset folder
datasets = 'datasets'
sub_data = 'SANJAYKUMAR'      # Change this to your person's name

path = os.path.join(datasets, sub_data)

if not os.path.isdir(path):
    os.makedirs(path)

# Image size
(width, height) = (130, 100)

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier(haar_file)

# Open webcam (0 = default webcam)
webcam = cv2.VideoCapture(0)

count = 1

while count < 51:
    print("Capturing Image:", count)

    ret, im = webcam.read()

    if not ret:
        print("Failed to access webcam")
        break

    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 4)

    for (x, y, w, h) in faces:
        # Draw rectangle around face
        cv2.rectangle(im, (x, y), (x + w, y + h), (255, 0, 0), 2)

        # Crop face
        face = gray[y:y + h, x:x + w]

        # Resize
        face_resize = cv2.resize(face, (width, height))

        # Save image
        cv2.imwrite('%s/%s.png' % (path, count), face_resize)

        count += 1

    cv2.imshow('OpenCV Face Capture', im)

    key = cv2.waitKey(10)

    # Press ESC to exit
    if key == ord('s'):
        break

webcam.release()
cv2.destroyAllWindows()

print("Dataset Created Successfully!")
