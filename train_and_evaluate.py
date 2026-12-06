"""Train the convolutional autoencoder on NORMAL chest X-rays and evaluate it.

Steps: build an enlarged validation set -> train (early stopping) -> pick a threshold
on validation -> evaluate once on the test set -> save model + config.

Expected data layout (after downloading the Kaggle dataset, see README):
    data/chest_xray/{train,val,test}/{NORMAL,PNEUMONIA}/
"""
import json
import os
import random
import shutil

import numpy as np
import tensorflow as tf
from sklearn.metrics import auc, classification_report, confusion_matrix, roc_curve
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping

IMG_SIZE = 128
BATCH_SIZE = 32
DATA = "data/chest_xray"
MODEL_PATH = "models/chest_xray_autoencoder_v3.keras"
CONFIG_PATH = "models/model_config.json"


def make_val_big(seed=42, extra_per_class=150):
    """The original val folder has only 16 images; build a larger one (158 + 158)."""
    out = f"{DATA}/val_big"
    if os.path.exists(out):
        return
    random.seed(seed)
    for cls in ("NORMAL", "PNEUMONIA"):
        os.makedirs(f"{out}/{cls}", exist_ok=True)
        for f in os.listdir(f"{DATA}/val/{cls}"):
            shutil.copy(f"{DATA}/val/{cls}/{f}", f"{out}/{cls}/{f}")
        files = os.listdir(f"{DATA}/train/{cls}")
        for f in random.sample(files, extra_per_class):
            shutil.move(f"{DATA}/train/{cls}/{f}", f"{out}/{cls}/{f}")


def load_dataset(folder, shuffle=True):
    """tf.data pipeline of grayscale 128x128 images scaled to [0, 1] (labels=None)."""
    ds = tf.keras.utils.image_dataset_from_directory(
        folder, labels=None, color_mode="grayscale",
        image_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE, shuffle=shuffle)
    return ds.map(lambda x: x / 255.0)


def load_images(folder):
    """Load every image in a folder into one NumPy array (for evaluation)."""
    ds = tf.keras.utils.image_dataset_from_directory(
        folder, labels=None, color_mode="grayscale",
        image_size=(IMG_SIZE, IMG_SIZE), batch_size=256, shuffle=False)
    return np.concatenate([b.numpy() / 255.0 for b in ds])


def build_autoencoder(img_size=IMG_SIZE):
    """Model B/C from the paper: 8x8x16 bottleneck, 39,649 parameters."""
    inputs = layers.Input(shape=(img_size, img_size, 1))
    x = inputs
    for f in (16, 32, 32, 16):                                   # encoder
        x = layers.Conv2D(f, 3, activation="relu", padding="same")(x)
        x = layers.MaxPooling2D(2, padding="same")(x)
    for f in (16, 32, 32, 16):                                   # decoder
        x = layers.Conv2DTranspose(f, 3, strides=2, activation="relu", padding="same")(x)
    outputs = layers.Conv2D(1, 3, activation="sigmoid", padding="same")(x)
    model = models.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="mse")
    return model


def reconstruction_error(model, images):
    recon = model.predict(images, verbose=0)
    return np.mean((images - recon) ** 2, axis=(1, 2, 3))


def main():
    make_val_big()

    # ---- train on NORMAL images only -------------------------------------------------
    train_ds = load_dataset(f"{DATA}/train/NORMAL")
    val_ds = load_dataset(f"{DATA}/val_big/NORMAL")
    model = build_autoencoder()
    model.summary()
    model.fit(train_ds.map(lambda x: (x, x)), validation_data=val_ds.map(lambda x: (x, x)),
              epochs=30,
              callbacks=[EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)])
    os.makedirs("models", exist_ok=True)
    model.save(MODEL_PATH)

    # ---- choose the threshold on the validation set ------------------------------------
    # Pneumonia images reconstruct with LOWER error, so the anomaly score is -error.
    val_n = reconstruction_error(model, load_images(f"{DATA}/val_big/NORMAL"))
    val_a = reconstruction_error(model, load_images(f"{DATA}/val_big/PNEUMONIA"))
    y_true = [0] * len(val_n) + [1] * len(val_a)
    score = -np.concatenate([val_n, val_a])
    fpr, tpr, thr = roc_curve(y_true, score)
    best = int(np.argmax(tpr - fpr))
    threshold = float(-thr[best])
    val_auc = auc(fpr, tpr)
    print(f"validation AUC: {val_auc:.4f} | threshold: {threshold:.7f} "
          f"| TPR {tpr[best]:.3f} FPR {fpr[best]:.3f}")

    # ---- final evaluation on the untouched test set ------------------------------------
    test_n = reconstruction_error(model, load_images(f"{DATA}/test/NORMAL"))
    test_a = reconstruction_error(model, load_images(f"{DATA}/test/PNEUMONIA"))
    y_true = [0] * len(test_n) + [1] * len(test_a)
    errors = np.concatenate([test_n, test_a])
    y_pred = (errors < threshold).astype(int)                    # anomaly if error < threshold
    print(classification_report(y_true, y_pred, target_names=["Normal", "Pneumonia"]))
    print(confusion_matrix(y_true, y_pred))
    f2, t2, _ = roc_curve(y_true, -errors)
    test_auc = auc(f2, t2)
    print(f"test AUC: {test_auc:.4f}")

    with open(CONFIG_PATH, "w") as f:
        json.dump({"model_file": os.path.basename(MODEL_PATH), "img_size": IMG_SIZE,
                   "threshold": threshold,
                   "decision_rule": "anomaly if reconstruction_error < threshold",
                   "validation_auc": round(val_auc, 4), "test_auc": round(test_auc, 4)}, f, indent=2)


if __name__ == "__main__":
    main()
