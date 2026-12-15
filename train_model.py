import cv2
import csv
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score


X = []
y = []


with open("dataset.csv", "r") as file:
    reader = csv.DictReader(file)

    for row in reader:
        image = cv2.imread(row["filename"], cv2.IMREAD_GRAYSCALE)

        if image is None:
            continue

        image = cv2.resize(image, (64, 64))
        image = image / 255.0
        image = image.reshape(-1)

        X.append(image)
        y.append(int(row["label"]))


X = np.array(X)
y = np.array(y)


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


model = SVC(kernel="linear")

model.fit(X_train, y_train)


y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)


print("==============================")
print("       SIGNNOVA ML TRAINING")
print("==============================")
print("Training completed!")
print("Test Accuracy:", round(accuracy * 100, 2), "%")


joblib.dump(model, "signnova_model.pkl")

print("Model saved successfully!")
