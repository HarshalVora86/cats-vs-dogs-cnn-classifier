# 🐾 Cats vs Dogs Image Classifier

A deep learning project that classifies a photo as a **cat** or a **dog**. It includes a CNN built from scratch in TensorFlow/Keras, a model trained with Google Teachable Machine, and a Streamlit web app for predictions.

## Features

- Upload a JPG or PNG image and get a prediction
- Confidence score for both classes
- Notebook showing the full CNN training workflow

## Tech Stack

Python, TensorFlow/Keras, Streamlit, NumPy, Pillow, OpenCV, Matplotlib, Google Teachable Machine

## Project Structure

```
cats-vs-dogs-cnn-classifier/
├── app.py                 # Streamlit app
├── CNN_Classifier.ipynb      # Custom CNN training notebook
├── Screenshots/           # README screenshots
├── model/
│   ├── keras_model.h5     # Teachable Machine model (used by the app)
│   └── labels.txt         # Class names
├── requirements.txt
├── .gitignore
└── README.md
```

## Getting Started

Requires Python 3.10 to 3.13.

```bash
git clone https://github.com/HarshalVora86/cats-vs-dogs-cnn-classifier.git
cd cats-vs-dogs-cnn-classifier
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`.

## Models

### 1. Teachable Machine model (used by the app)

An image model trained with transfer learning in Google Teachable Machine and exported in Keras format. Images are centre-cropped to 224×224 and scaled to the range -1 to 1.

| Item | Details |
|---|---|
| Training images | 19,664 (9,664 dog, 10,000 cat) |
| Epochs | 50 |
| Batch size | 32 |
| Learning rate | 0.01 |

**Training in progress**

![Teachable Machine training in progress](Screenshots/Screenshot%202026-12-25%20111600.png)

**Trained model with a sample prediction**

![Trained model predicting a dog image](Screenshots/Screenshot%202026-12-25%20112030.png)

### 2. Custom CNN (notebook)

| Item | Details |
|---|---|
| Input | 256×256 RGB, scaled to 0–1 |
| Architecture | 3 Conv2D blocks (32, 64, 128 filters) with batch normalization and max pooling, then Dense 128 and 64 with dropout, and a sigmoid output |
| Parameters | About 16.9 million |
| Loss / Optimizer | Binary cross-entropy / Adam |
| Epochs / Batch size | 10 / 32 |
| Training accuracy | 77.98% |
| Validation accuracy | 68.46% |

Accuracy figures are from the final epoch.

## Dataset

[Dogs vs Cats on Kaggle](https://www.kaggle.com/datasets/salader/dogsvscats). The notebook uses 20,000 training and 5,000 validation images. The dataset is not included in this repository.

To run the notebook (written for Google Colab), upload your own `kaggle.json` API token first.

## Limitations

- The app always answers Cat or Dog, even for an image containing neither.
- The custom CNN overfits: validation accuracy is well below training accuracy and varies between epochs.

## Future Improvements

- Add data augmentation and early stopping to the custom CNN
- Evaluate both models on the same test set

## Author

**Harshal Vora**
[GitHub](https://github.com/HarshalVora86) · [LinkedIn](https://www.linkedin.com/in/harshal-vora-344601251/)
