import cv2
import numpy as np
import os

# Helper Functions for KNN and face detection

def euclidean_distance(x1, x2):
    return np.sqrt(((x1 - x2) ** 2).sum())

# KNN algorithm for face recognition

def knn(train_data, train_labels, test_point, k=5):
    distances = []
    for i in range(train_data.shape[0]):
        d = euclidean_distance(test_point, train_data[i])
        distances.append((d, int(train_labels[i])))

    distances = sorted(distances)[:k]
    k_labels = [label for _, label in distances]
    unique_labels, counts = np.unique(k_labels, return_counts=True)
    return unique_labels[np.argmax(counts)]

# Load training data from .npy files

def load_data(data_path):
    face_data = []
    labels = []
    class_id = 0
    name_map = {}

    for file in os.listdir(data_path):
        if file.endswith('.npy'):
            data = np.load(os.path.join(data_path, file))
            data = data.reshape(data.shape[0], -1)
            face_data.append(data)

            label = class_id * np.ones((data.shape[0],), dtype=int)
            labels.append(label)
            name_map[class_id] = file[:-4]
            class_id += 1

    if not face_data:
        raise ValueError("No .npy data files found in the dataset path.")

    X = np.concatenate(face_data, axis=0)
    Y = np.concatenate(labels, axis=0)
    return X, Y, name_map

# Detect faces in the frame

def detect_faces(frame, face_cascade):
    faces = face_cascade.detectMultiScale(frame, 1.3, 5)
    if len(faces) == 0:
        return None
    return sorted(faces, key=lambda f: f[2]*f[3], reverse=True)

# Get the face section from the frame with an offset

def get_face_section(frame, x, y, w, h, offset=10):
    h_frame, w_frame = frame.shape[:2]
    x1 = max(0, x - offset)
    y1 = max(0, y - offset)
    x2 = min(w_frame, x + w + offset)
    y2 = min(h_frame, y + h + offset)
    return frame[y1:y2, x1:x2]

# Main code for face recognition

def main():
    data_path = './data/'  # Path to saved .npy files
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    cap = cv2.VideoCapture(0)

    print("Loading training data...")
    train_data, train_labels, name_map = load_data(data_path)
    print("Training data loaded:", train_data.shape)

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        faces = detect_faces(frame, face_cascade)
        if faces is not None:
            for (x, y, w, h) in faces[:1]:  # Only the largest face
                face_section = get_face_section(frame, x, y, w, h)
                face_section = cv2.resize(face_section, (100, 100))
                face_section_flat = face_section.flatten()

                predicted_label = knn(train_data, train_labels, face_section_flat)
                predicted_name = name_map.get(predicted_label, "Unknown")

                cv2.putText(frame, predicted_name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)

        cv2.imshow("Face Recognition", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

#Run it using magic command

if __name__ == "__main__":
    main()
