# Crop Disease Detection using Deep Learning

An AI-based web application that identifies diseases in **tomato, potato and pepper (bell pepper) leaves** from a single photo. It uses transfer learning with **MobileNetV2** and is compared against a baseline CNN trained from scratch. The project was built as a university AI project.

> **Disclaimer:** This tool gives a first diagnosis only. It is not a replacement for an agriculture expert.

## Problem

Crop diseases reduce yield and quality, and farmers often detect them late or misidentify them. Expert diagnosis is not always quickly available in rural areas, which can lead to wrong or late pesticide use. This project provides a fast first check using only a phone photo.

## Features

- Upload a leaf photo and get the predicted disease (or "healthy")
- Confidence score with the top 3 predictions
- Short description of the detected disease
- Low-confidence warning when the model is unsure
- Evaluation of two models: baseline CNN vs MobileNetV2 (transfer learning)

## Dataset

[PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) (Kaggle version with 3 crops)

- 15 classes, about 20,600 leaf images
- Crops: Tomato (10 classes), Potato (3 classes), Pepper bell (2 classes)
- The dataset is imbalanced (from 152 images in *Potato healthy* to 3,209 in *Tomato Yellow Leaf Curl Virus*)

The dataset is not included in this repository. Please download it from Kaggle and check its license there.

## Methodology

1. **Stratified split:** 70% train / 15% validation / 15% test (same class ratio in every split)
2. **Augmentation:** random flip, rotation, zoom and contrast (training only)
3. **Class imbalance:** balanced class weights during training
4. **Baseline CNN:** 4 convolutional blocks trained from scratch
5. **MobileNetV2 (ImageNet weights):**
   - Phase 1: train the new classification head with the base frozen
   - Phase 2: fine-tune the last 30 layers with a very small learning rate
6. **Evaluation:** accuracy, precision, recall, F1-score, confusion matrix on the unseen test set

## Results

> Fill in these numbers from your notebook (Section 9) before publishing.

| Model | Test accuracy | Macro F1 | Model size (MB) | Training time (min) |
|---|---|---|---|---|
| Baseline CNN | 0.8692 | 0.8572 | 3.0 | 9.7 |
| MobileNetV2 | 0.9141 | 0.9096 | 22.1 | 12.5 |

Add the confusion matrix and a screenshot of the app here, for example:

### Confusion matrix (MobileNetV2)
![MobileNetV2 confusion matrix](images/confusion_matrix_mobilenetv2.png)

### Confusion matrix (Baseline CNN)
![Baseline confusion matrix](images/confusion_matrix_baseline.png)

### App demo
![App home](images/app_home.png)
![App prediction](images/app_demo.png)

## Project structure

```
.
├── crop_disease_training.ipynb   
├── app.py                        
├── requirements.txt
├── class_names.json              
├── demo_images/                  
└── README.md
```

The trained model file `mobilenetv2_crop.keras` is not stored in this repository: [add your Google Drive download link here].

## How to run

### 1. Train the model (Google Colab)

1. Upload the dataset zip to Google Drive.
2. Open `crop_disease_training.ipynb` in Google Colab and select a **T4 GPU** runtime.
3. Set `ZIP_PATH` in Section 2 to your zip file path and run the cells in order.
4. Download `mobilenetv2_crop.keras` and `class_names.json` from the output folder in Drive.

### 2. Run the web app (locally)

1. Put `app.py`, `requirements.txt`, `mobilenetv2_crop.keras` and `class_names.json` in one folder.
2. Install the requirements:
   ```
   pip install -r requirements.txt
   ```
3. Start the app:
   ```
   streamlit run app.py
   ```

## Tech stack

Python, TensorFlow / Keras, scikit-learn, NumPy, Pandas, Matplotlib, Seaborn, Pillow, Streamlit, Google Colab

## Limitations

- Covers only 3 crops and 15 classes
- PlantVillage images are lab-style (clean background), so accuracy on real field photos can be lower
- Not tested with real farmers or in large-scale field conditions
- Gives a diagnosis only, not treatment or pesticide recommendations

## Future work

- Train on real field images and more crops
- Add Urdu language support for farmers
- Build a mobile app and add treatment guidance reviewed by agriculture experts
- Try other architectures (EfficientNet) and model optimization for phones

## Acknowledgements

- PlantVillage dataset (Hughes and Salathé; Penn State University)
- MobileNetV2 (Sandler et al., 2018), pretrained on ImageNet

## Author

Zeyaam Nayyer
