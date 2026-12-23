# ParkSmart AI

### Intelligent Parking Availability Detection Using Deep Learning and Computer Vision

## Overview

ParkSmart AI is an intelligent parking availability detection
system that combines Deep Learning, Object Detection and
Computer Vision to identify available and occupied parking
spaces from uploaded images.

The system integrates a custom-trained CNN for individual
parking-space classification and a pretrained YOLO model
for automatic parking detection. An interactive Streamlit
dashboard displays predictions and parking availability.

## Features

- Automatic parking-space detection
- Dynamic parking-space counting
- Available and occupied space classification
- High-detail detection using overlapping image tiles
- Duplicate detection removal
- Gap analysis for potentially missed parking spaces
- Interactive Streamlit dashboard
- Custom CNN evaluation and performance visualization

## Project Demonstration

[Watch ParkSmart AI in Action](https://drive.google.com/file/d/15mkdSBQen61ua8ZulxsqHM4jJu1dCiYn/view?usp=sharing)
## Technology Stack

- Python
- TensorFlow and Keras
- YOLO26m
- OpenCV
- NumPy and Pandas
- Matplotlib and Seaborn
- Scikit-learn
- Streamlit
- Google Colab
- Hugging Face

## System Architecture

### Custom CNN

PKLot Dataset → Image Preprocessing → Parking-Space
Extraction → CNN Training → Model Evaluation

### Automatic Parking Detection

Image Upload → YOLO Detection → Duplicate Removal →
Gap Analysis → Parking Availability Dashboard

## Dataset

The custom CNN was trained using parking-space crops
extracted from the PKLot dataset.

| Dataset Split | Samples |
|---|---:|
| Training | 9,501 |
| Validation | 2,401 |
| Testing | 2,499 |
| Total | 14,401 |

Dataset Source:
https://huggingface.co/datasets/dronefreak/PKLot

## CNN Model Configuration

| Parameter | Configuration |
|---|---|
| Input Size | 64 × 64 × 3 |
| Convolutional Layers | 3 |
| Filters | 16, 32, 64 |
| Activation | ReLU and Sigmoid |
| Optimizer | Adam |
| Loss Function | Binary Cross-Entropy |
| Epochs | 10 |
| Batch Size | 32 |
| Trainable Parameters | 171,169 |

## Model Evaluation

| Metric | Result |
|---|---:|
| Test Accuracy | 99.72% |
| Weighted Precision | 99.72% |
| Weighted Recall | 99.72% |
| Weighted F1-Score | 99.72% |
| Test Loss | 0.0178 |
| Correct Predictions | 2,492 |
| Incorrect Predictions | 7 |

These results represent custom CNN performance on held-out
PKLot parking-space crops, not automatic YOLO detection
accuracy on arbitrary parking images.

## Parking Detection Indicators

| Color | Status |
|---|---|
| Green | Predicted Available |
| Red | Predicted Occupied |
| Yellow | Potential Unverified Space |

Availability is calculated as the percentage of predicted
available spaces among YOLO-detected parking spaces.
Unverified candidates are excluded from this calculation.

## Project Structure

```text
ParkSmart-AI/
├── sample_images/
├── app.py
├── parking_detection.py
├── ParkSmart_AI.ipynb
├── ParkSmart_Final_Detection.ipynb
├── parksmart_model.keras
├── accuracy_graph.png
├── loss_graph.png
├── confusion_matrix.png
├── performance_graph.png
├── parking_detection_result.jpeg
├── classification_report.txt
├── dataset_source.txt
├── requirements.txt
└── README.md
```

## Installation and Usage

### Clone the Repository

```bash
git clone https://github.com/Pragati-haryani/ParkSmart-AI.git
cd ParkSmart-AI
```

### Install Dependencies

Using a Python virtual environment is recommended.

```bash
python -m pip install -r requirements.txt
```

### Run the Dashboard

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

Internet access is required for the initial pretrained model
download.

## Google Colab Notebooks

- ParkSmart_AI.ipynb: Dataset preprocessing, CNN training,
  model evaluation and classification.

- ParkSmart_Final_Detection.ipynb: Automatic parking detection,
  post-processing and availability analysis.

## Limitations

- Detection performance may vary with camera angles,
  lighting conditions and parking layouts.
- Some spaces may be missed or incorrectly classified.
- Gap analysis identifies potential spaces without
  confirming their occupancy.
- The current implementation processes static images.

## Future Scope

- Real-time CCTV integration
- Improved angled parking-space detection
- Expanded training datasets
- Faster model inference
- Smart campus parking management integration

## Credits and References

PKLot Dataset:
https://huggingface.co/datasets/dronefreak/PKLot

Research Paper:
https://doi.org/10.1016/j.eswa.2015.02.009

Pretrained YOLO Parking Detector:
https://huggingface.co/simahanyan/parking-lot-yolo26m

The custom CNN was trained as part of this project.
The YOLO detector is a third-party pretrained model used
for experimental evaluation. Its weights are not redistributed
in this repository.

## Contributors

- **Pragati Haryani** — AI Model Development, Computer Vision,
  Dashboard Development and Project Implementation.

- **Nanditaba Jadeja** — Project Documentation, Technical Report
  and Presentation.

## Project Status

Functional computer vision prototype for intelligent
parking availability detection.
