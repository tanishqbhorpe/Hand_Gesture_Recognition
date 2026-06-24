import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from skimage.feature import hog

from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report

dataset_path = "leapGestRecog"

data = []
labels = []

gesture_names = {
    "01_palm": "Palm",
    "02_l": "L",
    "03_fist": "Fist",
    "04_fist_moved": "Fist Moved",
    "05_thumb": "Thumb",
    "06_index": "Index",
    "07_ok": "OK",
    "08_palm_moved": "Palm Moved",
    "09_c": "C",
    "10_down": "Down"
}

print("Loading Images...")

for person_folder in os.listdir(dataset_path):

    person_path = os.path.join(dataset_path, person_folder)

    if not os.path.isdir(person_path):
        continue

    for gesture_folder in os.listdir(person_path):

        gesture_path = os.path.join(person_path, gesture_folder)

        if not os.path.isdir(gesture_path):
            continue

        # Use only first 50 images from each gesture folder
        for image_name in os.listdir(gesture_path)[:50]:

            image_path = os.path.join(gesture_path, image_name)

            try:
                img = cv2.imread(image_path)

                if img is None:
                    continue

                img = cv2.resize(img, (64, 64))

                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

                features = hog(
                    gray,
                    orientations=9,
                    pixels_per_cell=(8, 8),
                    cells_per_block=(2, 2),
                    transform_sqrt=True
                )

                data.append(features)
                labels.append(gesture_folder)

            except:
                continue

X = np.array(data)
y = np.array(labels)

print("\nDataset Loaded Successfully")
print("Total Images:", len(X))
print("Feature Shape:", X.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Images:", len(X_train))
print("Testing Images:", len(X_test))

print("\nTraining Linear SVM Model...\n")

model = LinearSVC(
    C=1.0,
    max_iter=5000,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# Display Sample Gesture Images

plt.figure(figsize=(12, 8))

shown = 0

for person_folder in os.listdir(dataset_path):

    person_path = os.path.join(dataset_path, person_folder)

    if not os.path.isdir(person_path):
        continue

    for gesture_folder in os.listdir(person_path):

        gesture_path = os.path.join(person_path, gesture_folder)

        images = os.listdir(gesture_path)

        if len(images) == 0:
            continue

        img_path = os.path.join(gesture_path, images[0])

        img = cv2.imread(img_path)

        if img is None:
            continue

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        plt.subplot(2, 5, shown + 1)
        plt.imshow(img)
        plt.title(gesture_names.get(gesture_folder, gesture_folder))
        plt.axis("off")

        shown += 1

        if shown == 10:
            break

    if shown == 10:
        break

plt.suptitle("Hand Gesture Classes")
plt.tight_layout()
plt.show()