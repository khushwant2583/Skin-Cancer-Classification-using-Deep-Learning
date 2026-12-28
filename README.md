# Skin Cancer Classification using Deep Learning

Classification of skin lesion images into 9 classes using PyTorch, comparing a basic CNN with pre-trained DenseNet121 and EfficientNetB4.

> **Disclaimer:** This is a student research project. It is not a medical diagnosis tool.

## Dataset

[Skin Cancer ISIC, 9 classes (Kaggle)](https://www.kaggle.com/datasets/nodoubttome/skin-cancer9-classesisic), downloaded with `kagglehub`.

Classes: actinic keratosis, basal cell carcinoma, dermatofibroma, melanoma, nevus, pigmented benign keratosis, seborrheic keratosis, squamous cell carcinoma and vascular lesion.

The `Train` folder is split 80% for training and 20% for validation. The `Test` folder (118 images) is used for testing.

## Method

- Images resized to 224×224 and normalized with ImageNet statistics
- DenseNet121 and EfficientNetB4 start from ImageNet weights and are fine-tuned
- Cross-entropy loss, Adam optimizer (learning rate 0.0001), batch size 32, 10 epochs

## Results

| Model | Training Accuracy (Epoch 10) | Validation Accuracy (Epoch 10) | Test Accuracy |
| :--- | :---: | :---: | :---: |
| Basic CNN | 48.9% | 49.7% | 28.0% |
| DenseNet121 (pre-trained) | 92.1% | 71.4% | 57.6% |
| EfficientNetB4 (pre-trained) | 82.5% | 67.8% | 57.6% |

### Key Findings

- Both pre-trained models clearly outperformed the basic CNN.
- DenseNet121 and EfficientNetB4 tied on test accuracy (57.6%). DenseNet121 had the higher validation accuracy (71.4%), so it is the selected model.
- DenseNet121 shows signs of overfitting, with a gap of about 21 points between training and validation accuracy.
- All models scored lower on the test set than on validation.

## How to Run

1. Open `skin_cancer_simple.ipynb` in Google Colab.
2. Select **Runtime → Change runtime type → GPU**.
3. Select **Runtime → Run all**.

## Web App

`app.py` is a Streamlit app that shows the results and classifies an uploaded image. The last notebook cell exports `model.pt`, `results.png` and `requirements.txt`. Place them beside `app.py`, then run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project Files

| File | Purpose |
| :--- | :--- |
| `skin_cancer_simple.ipynb` | Training, evaluation and export |
| `app.py` | Streamlit web app |

## Limitations

- The test set is small, so each image changes test accuracy by about 0.85 points.
- Classes are imbalanced, and per-class performance (including melanoma recall) has not been reported.
- No data augmentation or class weighting was used.
- The model has not been clinically validated.

## Future Work

- Add data augmentation and class weighting
- Report per-class precision and recall
- Save the best epoch using validation performance
- Add Grad-CAM to show which image regions influence predictions
