# Swimming Pool Segmentation from Four-Channel RGB-Infrared Aerial Imagery

## Project Overview

This project was developed as part of the Data Challenge 2026 and focuses on the automatic detection and segmentation of swimming pools in aerial imagery.

The dataset consists of 512 × 512 pixel four-channel aerial images containing RGB and infrared information. The task is formulated as a binary semantic segmentation problem, where each input image is processed to generate a binary mask identifying swimming pool areas.

A major challenge of the dataset is the strong class imbalance, since only a small proportion of the aerial images contain swimming pools. The project therefore includes data preparation, segmentation model development, inference, post-processing, and evaluation procedures designed for this type of imbalanced computer vision problem.

The implementation is developed in Python and includes scripts for training, inference, inspection, and evaluation of the segmentation results.

## Repository Structure

```text
data_challenge/
│
├── scripts/
│   └── Utility and execution scripts used throughout the project
│
├── src/
│   └── Main Python source code for data processing, modelling,
│       inference, and evaluation
│
├── ensemble_inference_inspection.txt
│   └── Inspection results related to ensemble inference
│
├── tta_final_inspection.txt
│   └── Final inspection results for Test-Time Augmentation (TTA)
│
├── tta_focused_inspection.txt
│   └── Focused inspection results for TTA predictions
│
├── tta_inspection.txt
│   └── General TTA inspection results
│
├── requirements.txt
│   └── Python package requirements
│
├── requirements-lock.txt
│   └── Locked package versions for reproducibility
│
└── .gitignore
    └── Specifies files and directories excluded from Git tracking
