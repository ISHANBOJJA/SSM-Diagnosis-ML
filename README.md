ALL CREDIT GOES TO ISHAN BOJJA AND AADARSH TALEPPADY




Superficial Spreading Melanoma (SSM) Detection using Machine Learning
Overview

Superficial Spreading Melanoma (SSM) is the most common form of melanoma, accounting for roughly 70% of cases. Early detection is critical, as delayed diagnosis significantly increases mortality risk.
This project aims to assist early melanoma screening by using a machine learning model to classify dermatoscopic images as SSM or NOT_SSM.

The system is designed as a screening tool, prioritizing high recall (sensitivity) to reduce the chance of missing real melanoma cases.

Project Goals

Develop a binary image classification model to detect SSM

Maximize recall to catch as many true SSM cases as possible

Evaluate performance using real, unseen test datasets

Provide a reproducible and transparent ML pipeline

Methodology

Model Architecture: EfficientNet-based Convolutional Neural Network

Framework: TensorFlow / Keras

Input: Dermatoscopic images resized to 224×224

Output: Probability score for SSM vs NOT_SSM

The model outputs a probability rather than a hard label. A decision threshold of 0.40 was selected to favor sensitivity over precision, aligning with medical screening best practices.

Dataset

Primary dataset sourced from RoboFlow’s melanoma-new dataset

Supplemented with additional curated dermatoscopic images

Images labeled as:

Superficial-Spreading-Melanoma

NOT_SSM

Data Splits

Training set

Validation set

Multiple independent test sets

Test datasets were never used during training to prevent data leakage.

Performance

At a decision threshold of 0.40, the model achieved:

Accuracy: 81.3%

Precision: 79.2%

Recall: 93.65%

High recall indicates the model successfully identifies most real SSM cases, making it suitable for early screening rather than final diagnosis.

Key Features

Adjustable classification threshold

Batch image evaluation

Progress bar during inference

Confusion matrix and performance visualization

Designed for extensibility and future improvements

Limitations

Not a medical diagnostic device

Performance depends on image quality and dataset diversity

False positives are expected due to recall-focused tuning

This tool is intended to assist, not replace, professional medical evaluation.

Future Improvements

Multiclass melanoma classification

Integration with explainability tools (Grad-CAM)

Clinical dataset validation

Web or desktop interface for easier use

Disclaimer

⚠️ This project is for educational and research purposes only.
It is not approved for clinical use and should not be used to make medical decisions.
