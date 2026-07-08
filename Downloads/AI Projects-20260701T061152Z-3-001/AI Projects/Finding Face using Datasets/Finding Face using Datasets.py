import cv2
import numpy as np
import os

haar_file = 'haarcascade_frontalface_default.xml'
datasets = 'datasets'

print("Training...")

(images, labels, names, id) = ([], [], {}, 0)

for (subdirs, dirs, files) in os.walk(datasets):
    for subdir in dirs:

        names[id] = subdir

        subjectpath = os.path.join(datasets, subdir)

        for filename in os.listdir(subjectpath):

            path = os.path.join(subjectpath, filename)

            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

            if img is None:
                continue

            images.append(img)
            labels.append(id)

        id += 1

(width, height) = (130, 100)

images = [cv2.resize(img, (width, height)) for img in images]

images = np.array(images)
labels = np.array(labels)

# Create recognizer
model = cv2.face.FisherFaceRecognizer_create()

# You can also use:
# model = cv2.face.LBPHFaceRecognizer_create()

model.train(images, labels)

face_cascade = cv2.CascadeClassifier(haar_file)

webcam = cv2.VideoCapture(0)

cnt = 0

while True:

    ret, im = webcam.read()

    if not ret:
        break

    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:

        face = gray[y:y+h, x:x+w]

        face_resize = cv2.resize(face, (width, height))

        prediction = model.predict(face_resize)

        cv2.rectangle(im, (x, y), (x+w, y+h), (0,255,0), 2)

        if prediction[1] < 800:

            cv2.putText(
                im,
                '%s - %.0f' % (names[prediction[0]], prediction[1]),
                (x-10, y-10),
                cv2.FONT_HERSHEY_PLAIN,
                1,
                (0,255,0)
            )

            print(names[prediction[0]])
            cnt = 0

        else:

            cnt += 1

            cv2.putText(
                im,
                'Unknown',
                (x-10, y-10),
                cv2.FONT_HERSHEY_PLAIN,
                1,
                (0,0,255)
            )

            if cnt > 100:
                print("Unknown Person")
                cv2.imwrite("input.jpg", im)
                cnt = 0

    cv2.imshow("OpenCV", im)

    key = cv2.waitKey(10)

    if key == ord('s'):
        break

webcam.release()
cv2.destroyAllWindows()
