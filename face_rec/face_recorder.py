import cv2
import numpy as np

#1  Initialize camera
cap = cv2.VideoCapture(0)

#2  Haar Cascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

#3  Ask for the name of the person
file_name = input("Enter the name of the person whose recognition is: ")

#4  Storage list
face_data = []
dataset = './data/'
skip = 0

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray_frame, 1.3, 5)

    if len(faces) == 0:
        cv2.imshow("Vcam", frame)
        keypressed = cv2.waitKey(1) & 0xFF
        if keypressed == ord('q'):
            break
        continue

#5  Sort faces based on area (largest face first)
    faces = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)
    x, y, w, h = faces[0]

#6  Draw bounding box
    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

#7  Extract face section + offset
    offset = 10
    face_section = frame[y - offset:y + h + offset, x - offset:x + w + offset]
    face_section = cv2.resize(face_section, (100, 100))

#8  Every 10th frame, store the face section
    skip += 1
    if skip % 10 == 0:
        face_data.append(face_section)
        print(f"Captured face #{len(face_data)}")

#9  Show windows
    cv2.imshow("Vcam", frame)
    cv2.imshow("Face Section", face_section)

#10 Exit on 'q' key
    keypressed = cv2.waitKey(1) & 0xFF
    if keypressed == ord('q'):
        break

#11 Convert list to numpy array
if len(face_data) > 0:
    face_data = np.asarray(face_data)
    face_data = face_data.reshape((face_data.shape[0], -1))  # flatten each image
    print("Final data shape:", face_data.shape)

#12 Save to disk
    np.save(dataset + file_name + '.npy', face_data)
    print("Data Successfully Saved at", dataset + file_name + '.npy')
else:
    print("No face data was collected. Try again with better lighting or positioning.")

#13 Release resources
cap.release()
cv2.destroyAllWindows()
