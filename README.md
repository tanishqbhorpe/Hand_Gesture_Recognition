# Hand Gesture Recognition using SVM

## Overview

This project implements a Hand Gesture Recognition System using Machine Learning and Computer Vision techniques. The model classifies different hand gestures from image data using Histogram of Oriented Gradients (HOG) feature extraction and a Linear Support Vector Machine (SVM).

## Objective

Develop a hand gesture recognition model that can accurately identify and classify different hand gestures from image data, enabling intuitive human-computer interaction and gesture-based control systems.

## Dataset

Dataset Used: LeapGestRecog Dataset

The dataset contains images of 10 different hand gesture classes:

- Palm
- L
- Fist
- Fist Moved
- Thumb
- Index
- OK
- Palm Moved
- C
- Down

## Technologies Used

- Python
- OpenCV
- NumPy
- Scikit-Learn
- Scikit-Image
- Matplotlib

## Machine Learning Algorithm

- Histogram of Oriented Gradients (HOG)
- Linear Support Vector Machine (Linear SVM)

## Project Workflow

1. Load gesture images from the dataset
2. Resize and preprocess images
3. Extract HOG features
4. Split dataset into training and testing sets
5. Train Linear SVM classifier
6. Evaluate model performance
7. Visualize gesture classes

## Results

- Total Images Used: 5000
- Training Images: 4000
- Testing Images: 1000
- Feature Shape: (5000, 1764)
- Model Accuracy: 99.9%

### Classification Performance

| Metric | Score |
|----------|----------|
| Accuracy | 99.9% |
| Precision | 1.00 |
| Recall | 1.00 |
| F1-Score | 1.00 |

## Output

The model successfully classifies hand gestures with near-perfect accuracy using HOG feature extraction and Linear SVM classification.

## Project Structure

```
Hand_Gesture_Recognition/
│
├── leapGestRecog/
├── hand_gesture_recognition.py
├── README.md
├── requirements.txt
└── screenshots/
```

## Future Improvements

- Real-time webcam gesture recognition
- Deep Learning based CNN implementation
- Gesture-controlled applications
- Human-computer interaction systems

## Author

Tanishq Bhorpe

Internship Project - Prodigy InfoTech
