# ============================================================
#  Face Mask Detection — Model Training
#  Beginner-Friendly | TensorFlow/Keras + OpenCV
# ============================================================

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import AveragePooling2D, Dropout, Flatten, Dense, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ── Settings ────────────────────────────────────────────────
DATASET_DIR   = "dataset"          # folder containing with_mask / without_mask
CATEGORIES    = ["with_mask", "without_mask"]
IMAGE_SIZE    = (224, 224)         # MobileNetV2 expects 224x224
LEARNING_RATE = 1e-4
EPOCHS        = 20
BATCH_SIZE    = 32
MODEL_OUTPUT  = "mask_detector.h5" # saved model file

# ── Step 1: Load Images ──────────────────────────────────────
print("[INFO] Loading images from dataset...")
data   = []
labels = []

for category in CATEGORIES:
    folder = os.path.join(DATASET_DIR, category)
    for filename in os.listdir(folder):
        img_path = os.path.join(folder, filename)
        try:
            image = load_img(img_path, target_size=IMAGE_SIZE)
            image = img_to_array(image)
            image = preprocess_input(image)   # scale pixels to [-1, 1]
            data.append(image)
            labels.append(category)
        except Exception as e:
            print(f"  Skipping {img_path}: {e}")

data   = np.array(data, dtype="float32")
labels = np.array(labels)
print(f"[INFO] Loaded {len(data)} images.")

# ── Step 2: Encode Labels ────────────────────────────────────
# with_mask → [1]  |  without_mask → [0]
lb     = LabelBinarizer()
labels = lb.fit_transform(labels)

# ── Step 3: Split Data ───────────────────────────────────────
(trainX, testX, trainY, testY) = train_test_split(
    data, labels, test_size=0.20, stratify=labels, random_state=42
)

# ── Step 4: Data Augmentation ────────────────────────────────
aug = ImageDataGenerator(
    rotation_range=20,
    zoom_range=0.15,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    horizontal_flip=True,
    fill_mode="nearest"
)

# ── Step 5: Build Model (Transfer Learning) ──────────────────
print("[INFO] Building model...")

# Load MobileNetV2 without its top classification layers
baseModel = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_tensor=Input(shape=(224, 224, 3))
)

# Freeze base layers — we only train the new head
for layer in baseModel.layers:
    layer.trainable = False

# Add our custom classification head
headModel = baseModel.output
headModel = AveragePooling2D(pool_size=(7, 7))(headModel)
headModel = Flatten(name="flatten")(headModel)
headModel = Dense(128, activation="relu")(headModel)
headModel = Dropout(0.5)(headModel)
headModel = Dense(1, activation="sigmoid")(headModel)   # 1 = mask, 0 = no mask

model = Model(inputs=baseModel.input, outputs=headModel)

# ── Step 6: Compile ──────────────────────────────────────────
model.compile(
    loss="binary_crossentropy",
    optimizer=Adam(learning_rate=LEARNING_RATE),
    metrics=["accuracy"]
)

# ── Step 7: Train ────────────────────────────────────────────
print(f"[INFO] Training for {EPOCHS} epochs...")
history = model.fit(
    aug.flow(trainX, trainY, batch_size=BATCH_SIZE),
    steps_per_epoch=len(trainX) // BATCH_SIZE,
    validation_data=(testX, testY),
    validation_steps=len(testX) // BATCH_SIZE,
    epochs=EPOCHS
)

# ── Step 8: Save Model ───────────────────────────────────────
model.save(MODEL_OUTPUT)
print(f"[INFO] Model saved to '{MODEL_OUTPUT}'")

# ── Step 9: Plot Training Curves ─────────────────────────────
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"],       label="Train Accuracy")
plt.plot(history.history["val_accuracy"],   label="Val Accuracy")
plt.title("Accuracy over Epochs")
plt.xlabel("Epoch"); plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"],           label="Train Loss")
plt.plot(history.history["val_loss"],       label="Val Loss")
plt.title("Loss over Epochs")
plt.xlabel("Epoch"); plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.savefig("training_plot.png")
print("[INFO] Training plot saved to 'training_plot.png'")
plt.show()
