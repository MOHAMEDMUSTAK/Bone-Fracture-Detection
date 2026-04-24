import tensorflow as tf
import numpy as np
import cv2
import glob
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

IMG_SIZE = 224

# -----------------------------
# LOAD MODEL
# -----------------------------
model = tf.keras.models.load_model(
    "C:/Users/MOHAMED MUSTAK M/Documents/Bone_FractureAI/bone_fracture_multitask.keras"
)

# -----------------------------
# DATA PATH (UPDATE HERE)
# -----------------------------
test_path = "C:/Users/MOHAMED MUSTAK M/Downloads/CNNPR/Dataset/test"

# -----------------------------
# GET ONLY HAND + ELBOW IMAGES
# -----------------------------
image_paths = []

image_paths += glob.glob(test_path + "/Hand/**/*.png", recursive=True)
image_paths += glob.glob(test_path + "/Hand/**/*.jpg", recursive=True)

image_paths += glob.glob(test_path + "/Elbow/**/*.png", recursive=True)
image_paths += glob.glob(test_path + "/Elbow/**/*.jpg", recursive=True)

print("Total images found:", len(image_paths))

# -----------------------------
# STORE RESULTS
# -----------------------------
y_true = []
y_pred = []
y_prob = []

# -----------------------------
# LOOP THROUGH IMAGES
# -----------------------------
for img_path in image_paths:

    # Label detection
    if "positive" in img_path.lower():
        label = 1
    else:
        label = 0

    img = cv2.imread(img_path)

    if img is None:
        continue

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.expand_dims(img, 0)

    # Prediction
    _, fracture_pred = model.predict(img, verbose=0)

    prob = float(fracture_pred[0][0])
    pred = 1 if prob > 0.5 else 0

    y_true.append(label)
    y_pred.append(pred)
    y_prob.append(prob)

# -----------------------------
# CHECK DATA
# -----------------------------
print("Samples processed:", len(y_true))

# -----------------------------
# METRICS
# -----------------------------
y_true = np.array(y_true)
y_pred = np.array(y_pred)
y_prob = np.array(y_prob)

accuracy = np.mean(y_true == y_pred)
auc = roc_auc_score(y_true, y_prob)

print("\n✅ Accuracy:", round(accuracy * 100, 2), "%")
print("✅ AUC Score:", round(auc, 3))

print("\n📊 Confusion Matrix:")
print(confusion_matrix(y_true, y_pred))

print("\n📄 Classification Report:")
print(classification_report(y_true, y_pred))