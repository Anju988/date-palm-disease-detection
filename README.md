# date-palm-disease-detection
Here are the date palm datasets on Kaggle that I could confirm links for:  1. Aerial palm tree detection https://www.kaggle.com/datasets/riotulab/aerial-images-of-palm-trees
# Date Palm Leaf Disease Classification

A convolutional neural network (CNN), built with TensorFlow/Keras, that classifies images of date palm leaves into 4 classes.

## Features

- Image augmentation: rotation, width and height shifts, zoom and horizontal flip
- A compact CNN trained from scratch
- Automatic saving of the model with the best validation accuracy
- Plots of training and validation accuracy and loss

## Model architecture

| Layer | Details |
|---|---|
| Input | 150 × 150 RGB image |
| Conv2D + MaxPooling | 32 filters, 3 × 3, ReLU |
| Conv2D + MaxPooling | 64 filters, 3 × 3, ReLU |
| Flatten | |
| Dense | 128 units, ReLU |
| Dropout | 0.5 |
| Output | 4 units, softmax |

## Training settings

| Setting | Value |
|---|---|
| Optimizer | Adam (learning rate 0.001) |
| Loss | Categorical cross-entropy |
| Batch size | 40 |
| Epochs | 100 |

## Dataset

The dataset is not included in this repository. Arrange your images with one folder per class:

```
code/date-palm/dataset/
├── train/
│   ├── class_1/
│   ├── class_2/
│   ├── class_3/
│   └── class_4/
└── test/
    ├── class_1/
    ├── class_2/
    ├── class_3/
    └── class_4/
```

Replace `class_1` to `class_4` with your class names.

**Note:** the `test` folder is currently used as validation data during training, with the same augmentation as the training data. Its accuracy is therefore not an independent test result.

## Installation

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install tensorflow matplotlib pillow scipy
```

## Usage

```bash
python train.py
```

Run the command from the folder that contains `code/`, so the dataset paths resolve.

## Output

- `best_date_palm_leaf_disease_model4.h5`: the model with the highest validation accuracy
- `date_palm_leaf_disease_model4.h5`: the model after the final epoch
- A plot of accuracy and loss over training
