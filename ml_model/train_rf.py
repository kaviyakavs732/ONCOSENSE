import os
import cv2
import numpy as np
import joblib
from tensorflow.keras.models import load_model, Model
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# =========================
# 🔄 LOAD CNN MODEL
# =========================
print("🔄 Loading CNN model...")
cnn_model = load_model("breast_cancer_cnn_final.h5")
print("✅ CNN Loaded!")

# =========================
# 🧠 CREATE FEATURE EXTRACTOR
# =========================
feature_extractor = Model(
    inputs=cnn_model.input,
    outputs=cnn_model.layers[-2].output   # 🔥 IMPORTANT
)

IMG_SIZE = 224

# =========================
# 🔍 FEATURE EXTRACTION
# =========================
def extract_features(data_dir):
    features = []
    labels = []

    categories = ["benign", "malignant"]

    for category in categories:
        path = os.path.join(data_dir, category)

        if not os.path.exists(path):
            print(f"❌ Path not found: {path}")
            continue

        label = 0 if category == "benign" else 1

        for img_name in os.listdir(path):

            # ❌ Skip mask images
            if "_mask" in img_name:
                continue

            try:
                img_path = os.path.join(path, img_name)

                img = cv2.imread(img_path)
                if img is None:
                    continue

                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                img = img / 255.0
                img = np.expand_dims(img, axis=0)

                # 🔥 Extract deep features (NOT final output)
                feature = feature_extractor.predict(img, verbose=0)

                features.append(feature.flatten())
                labels.append(label)

            except Exception as e:
                print(f"Error loading {img_name}: {e}")

    return np.array(features), np.array(labels)

# =========================
# 📂 DATASET PATH
# =========================
data_path = r"C:\Users\laree\OneDrive\Documents\oncosense_projectfinal\oncosense\ml_model\dataset\train"

print("🔄 Extracting features from images...")
X, y = extract_features(data_path)

print("✅ Features extracted!")
print("Feature shape:", X.shape)

# =========================
# 🔀 TRAIN / TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# 🌲 TRAIN RANDOM FOREST
# =========================
print("🌲 Training Random Forest...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# =========================
# 📊 ACCURACY
# =========================
accuracy = rf_model.score(X_test, y_test)
print(f"✅ RF Accuracy: {accuracy * 100:.2f}%")

# =========================
# 💾 SAVE MODEL
# =========================
joblib.dump(rf_model, "rf_model.pkl")
print("✅ RF model saved as rf_model.pkl")