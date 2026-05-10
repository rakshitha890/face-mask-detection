import numpy as np
import os
import cv2

print("🚀 CODE STARTED")
from sklearn.model_selection import train_test_split
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import AveragePooling2D, Flatten, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.layers import GlobalAveragePooling2D

# -------------------------------
# 1. Load Dataset
# -------------------------------

data = []
labels = []

categories = ["with_mask", "without_mask"]
dataset_path = "dataset"

for category in categories:
    path = os.path.join(dataset_path, category)
    label = categories.index(category)

    print(f"📂 Loading {category}...")

    for img in os.listdir(path)[:2000]:
        try:
            img_path = os.path.join(path, img)
            image = cv2.imread(img_path)

            if image is None:
                continue

            image = cv2.resize(image, (128, 128))
            data.append(image)
            labels.append(label)

        except Exception as e:
            print("Error:", e)

print("✅ Data loaded")
print("Total images:", len(data))

print("✅ REACHED PREPROCESS STEP")


# -------------------------------
# 2. Preprocess Data
# -------------------------------

data = np.array(data, dtype="float32") / 255.0
labels = np.array(labels)

print("Data shape:", data.shape)
print("Labels shape:", labels.shape)
print("Total images:", len(data))


# -------------------------------
# 3. Train-Test Split
# -------------------------------

(trainX, testX, trainY, testY) = train_test_split(
    data, labels, test_size=0.2, random_state=42
)

print("Train size:", trainX.shape)
print("Test size:", testX.shape)


# -------------------------------
# 4. Build Model (MobileNetV2)
# -------------------------------

baseModel = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(128, 128, 3)
)

# Freeze base layers
for layer in baseModel.layers:
    layer.trainable = False

# Custom head
headModel = baseModel.output
headModel = GlobalAveragePooling2D()(headModel)
headModel = Flatten()(headModel)
headModel = Dense(128, activation="relu")(headModel)
headModel = Dropout(0.5)(headModel)
headModel = Dense(2, activation="softmax")(headModel)

model = Model(inputs=baseModel.input, outputs=headModel)

# -------------------------------
# 5. Compile Model
# -------------------------------

model.compile(
    loss="sparse_categorical_crossentropy",
    optimizer=Adam(learning_rate=1e-4),
    metrics=["accuracy"]
)

# -------------------------------
# 6. Train Model
# -------------------------------
print("Model built successfully")
print("🚀 Training model...")

history = model.fit(
    trainX, trainY,
    validation_data=(testX, testY),
    epochs=5,
    batch_size=16
)

# -------------------------------
# 7. Save Model
# -------------------------------

os.makedirs("model", exist_ok=True)
model.save("model/mask_detector.keras")

print("✅ Model saved successfully!")
