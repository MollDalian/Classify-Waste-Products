"""Final Project: Classify Waste Products Using Transfer Learning (VGG16).

Classifies waste images as Organic (O) or Recyclable (R).
Covers tasks 1-10 of the assignment; each is marked with "# TASK n".
"""
import os
import urllib.request
import zipfile

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras.layers import Dense, Dropout, Flatten
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ---------------------------------------------------------------- TASK 1
print("TensorFlow version:", tf.__version__)

# ------------------------------------------------------------- Data setup
DATA_URL = ("https://cf-courses-data.s3.us.cloud-object-storage.appdomain."
            "cloud/kd6057VPpABQ2FqCbgu9YQ/o-vs-r-split-reduced-1200.zip")
DATA_ROOT = "o-vs-r-split"          # folder that holds train/ and test/
IMG_H, IMG_W = 150, 150
BATCH_SIZE = 32
EPOCHS = 5
SEED = 42

tf.random.set_seed(SEED)
np.random.seed(SEED)

if not os.path.isdir(DATA_ROOT):
    zip_path = "o-vs-r-split-reduced-1200.zip"
    print("Downloading dataset...")
    urllib.request.urlretrieve(DATA_URL, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(".")

train_dir = os.path.join(DATA_ROOT, "train")
test_dir = os.path.join(DATA_ROOT, "test")

train_datagen = ImageDataGenerator(rescale=1.0 / 255, validation_split=0.2)
test_datagen = ImageDataGenerator(rescale=1.0 / 255)

train_generator = train_datagen.flow_from_directory(
    train_dir, target_size=(IMG_H, IMG_W), batch_size=BATCH_SIZE,
    class_mode="binary", subset="training", seed=SEED, shuffle=True)

val_generator = train_datagen.flow_from_directory(
    train_dir, target_size=(IMG_H, IMG_W), batch_size=BATCH_SIZE,
    class_mode="binary", subset="validation", seed=SEED, shuffle=False)

# ---------------------------------------------------------------- TASK 2
test_generator = test_datagen.flow_from_directory(
    test_dir, target_size=(IMG_H, IMG_W), batch_size=BATCH_SIZE,
    class_mode="binary", shuffle=False, seed=SEED)

# ---------------------------------------------------------------- TASK 3
print("Length of train_generator:", len(train_generator))


# ---------------------------------------------------------- Model builders
def build_model(base):
    return Sequential([
        base,
        Flatten(),
        Dense(512, activation="relu"),
        Dropout(0.3),
        Dense(512, activation="relu"),
        Dropout(0.3),
        Dense(1, activation="sigmoid"),
    ])


# ---- Model 1: feature extraction (VGG16 frozen)
base_model = VGG16(weights="imagenet", include_top=False,
                   input_shape=(IMG_H, IMG_W, 3))
for layer in base_model.layers:
    layer.trainable = False

extract_feat_model = build_model(base_model)

# ---------------------------------------------------------------- TASK 4
extract_feat_model.summary()

# ---------------------------------------------------------------- TASK 5
extract_feat_model.compile(loss="binary_crossentropy",
                           optimizer=Adam(learning_rate=1e-4),
                           metrics=["accuracy"])

history_extract_feat = extract_feat_model.fit(
    train_generator, epochs=EPOCHS, validation_data=val_generator)

# ---- Model 2: fine-tuning (unfreeze last VGG16 block)
base_model_ft = VGG16(weights="imagenet", include_top=False,
                      input_shape=(IMG_H, IMG_W, 3))
base_model_ft.trainable = True
for layer in base_model_ft.layers:
    layer.trainable = layer.name.startswith("block5")

fine_tune_model = build_model(base_model_ft)
fine_tune_model.compile(loss="binary_crossentropy",
                        optimizer=Adam(learning_rate=1e-5),
                        metrics=["accuracy"])

history_fine_tune = fine_tune_model.fit(
    train_generator, epochs=EPOCHS, validation_data=val_generator)

# Test-set evaluation
for name, m in [("Extract features", extract_feat_model),
                ("Fine-tuned", fine_tune_model)]:
    loss, acc = m.evaluate(test_generator, verbose=0)
    print(f"{name} model - test loss: {loss:.4f}, test accuracy: {acc:.4f}")


# --------------------------------------------------------------- Plot helper
def plot_curves(history, metric, title):
    plt.figure(figsize=(8, 5))
    plt.plot(history.history[metric], label=f"Training {metric}")
    plt.plot(history.history[f"val_{metric}"], label=f"Validation {metric}")
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(metric.capitalize())
    plt.legend()
    plt.show()


# ---------------------------------------------------------------- TASK 6
plot_curves(history_extract_feat, "accuracy",
            "Extract Features Model - Accuracy")

# ---------------------------------------------------------------- TASK 7
plot_curves(history_fine_tune, "loss", "Fine-Tuned Model - Loss")

# ---------------------------------------------------------------- TASK 8
plot_curves(history_fine_tune, "accuracy", "Fine-Tuned Model - Accuracy")

# ------------------------------------------------- Tasks 9 and 10: images
class_names = {v: k for k, v in test_generator.class_indices.items()}


def plot_test_image(model, model_name, index_to_plot=1):
    test_generator.reset()
    images, labels = next(test_generator)
    pred = float(model.predict(images, verbose=0)[index_to_plot][0])
    pred_class = int(pred > 0.5)
    plt.figure(figsize=(4, 4))
    plt.imshow(images[index_to_plot])
    plt.title(f"{model_name}\nActual: {class_names[int(labels[index_to_plot])]}"
              f" | Predicted: {class_names[pred_class]} ({pred:.2f})")
    plt.axis("off")
    plt.show()


# ---------------------------------------------------------------- TASK 9
plot_test_image(extract_feat_model, "Extract Features Model", index_to_plot=1)

# --------------------------------------------------------------- TASK 10
plot_test_image(fine_tune_model, "Fine-Tuned Model", index_to_plot=1)
