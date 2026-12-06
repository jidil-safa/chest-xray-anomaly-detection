# Deep Learning-Based Anomaly Detection System for Medical Diagnosis Support

A convolutional autoencoder trained **only on normal chest X-rays** to flag abnormal ones, with a
Streamlit web demo. Built in Google Colab with TensorFlow/Keras on the Kaggle
[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) dataset.

> **Educational prototype. Not a medical device and not for diagnosis.**

## Idea

An autoencoder compresses an image and rebuilds it. Trained on normal X-rays only, it is expected to
rebuild normal images well and abnormal images poorly, so the reconstruction error acts as an anomaly
score. No disease labels are used for training.

## Key finding

In all three models tried, **pneumonia images were reconstructed with *lower* error than normal images**,
the opposite of the usual assumption. The decision rule was therefore inverted:
`anomaly if reconstruction_error < threshold`. Details and the diagnostic experiments are in the
documentation PDF in `docs/`.

## Results (held-out test set: 234 normal, 390 pneumonia)

| Metric | Value |
|---|---|
| Threshold (chosen on validation set) | 0.00424 |
| Validation AUC (after inversion) | 0.755 |
| Test AUC | 0.705 |
| Test accuracy | 62.7% |
| Recall, pneumonia / normal | 50.3% / 83.3% |

Accuracy is close to the 62.5% of a classifier that always predicts pneumonia, so AUC and class-wise
recall are the more informative numbers. Performance is moderate; see the limitations in the PDF.

## Model

Final model (Model C): 4 x [Conv2D + MaxPool] with 16, 32, 32, 16 filters, an 8x8x16 bottleneck,
4 x Conv2DTranspose, sigmoid output; 39,649 parameters; input 128x128 grayscale; MSE loss, Adam,
early stopping on validation loss.

## Repository structure

```
app.py                    Streamlit demo
train_and_evaluate.py     builds the validation split, trains, picks the threshold, evaluates
requirements.txt
models/                   put chest_xray_autoencoder_v3.keras here; model_config.json holds the threshold
docs/                     project documentation (PDF)
```

## Get the data

```bash
pip install kaggle          # then place your kaggle.json in ~/.kaggle/  (never commit it)
kaggle datasets download -d paultimothymooney/chest-xray-pneumonia
unzip -q chest-xray-pneumonia.zip -d data
```

This should give `data/chest_xray/{train,val,test}/{NORMAL,PNEUMONIA}`.

## Train and evaluate

A GPU is recommended; Google Colab (T4) works well.

```bash
pip install -r requirements.txt
python train_and_evaluate.py
```

## Run the demo

Local (with the model file in `models/`):

```bash
pip install -r requirements.txt
streamlit run app.py
```

In Google Colab (model saved in Google Drive), after mounting Drive and installing Streamlit and
cloudflared:

```python
!MODEL_PATH=/content/drive/MyDrive/chest_xray_autoencoder_v3.keras streamlit run app.py &>/content/logs.txt &
!sleep 5
!./cloudflared-linux-amd64 tunnel --url http://localhost:8501 &>/content/cloudflared_logs.txt &
!sleep 8
!grep -o 'https://[a-zA-Z0-9.-]*trycloudflare.com' /content/cloudflared_logs.txt
```

## Limitations

Small validation set (316 images) used for model selection and thresholding; split by image rather than
by patient; pediatric single-center data; no external validation; the model does not say which condition
is present. The reason for the inverted error behavior was not tested directly.

## Author

Jidil Safa, Department of Computer Science, Yenepoya Institute of Arts, Science, Commerce & Management,
Yenepoya (Deemed to be University), Kulur, Mangaluru, Karnataka, India.
