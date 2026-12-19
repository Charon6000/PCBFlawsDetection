# PCB Flaws Detection

A PyTorch-based machine learning project designed to classify defects in cropped PCB (Printed Circuit Board) images.

> **Note:** Bounding box visualization around detected defects is currently under development.

## Environment Setup

Navigate to the `backend` directory and install the required dependencies.

```bash
cd backend

# Create a virtual environment
python -m venv venv

# Activate the virtual environment

# Windows
./venv/Scripts/activate

# Linux / macOS
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Dataset

This project uses the [PCB Defect Dataset](https://www.kaggle.com/datasets/norbertelter/pcb-defect-dataset/data) available on Kaggle.

Download the dataset and place its contents in the `backend/data` directory.

### Initial Dataset Structure

Initially, the dataset should have the following structure:

```text
backend/
└── data/
    ├── train/
    │   ├── images/
    │   └── labels/
    ├── val/
    │   ├── images/
    │   └── labels/
    └── test/
        ├── images/
        └── labels/
```

The `train`, `val`, and `test` directories contain images and their corresponding label files. These labels include the defect class and bounding box coordinates.

For this project, we only need a single directory containing all images and a corresponding directory containing their labels.

To automatically reorganize the dataset into the required structure, run:

```bash
python sort.py
```

## Model Optimization and Training

The project currently uses a **ResNet34** architecture to classify PCB defects.

The `optimize.py` script automatically trains and evaluates multiple model configurations to find the best-performing model.

During optimization, the script:

- Experiments with different `learning_rate` values.
- Tests various `weight_decay` configurations.
- Monitors model performance throughout training.
- Uses early stopping to terminate trials that stop improving.
- Selects the best-performing model based on evaluation results.

### Running Optimization

Execute the following command from the `backend` directory:

```bash
python optimize.py --epochs <number> --trials <number>
```

**Arguments:**

| Argument | Description |
|---|---|
| `--epochs` | Maximum number of training epochs per trial. |
| `--trials` | Number of different configurations to evaluate. |

### Current Model Performance

The best-performing ResNet34 model currently achieves a test set score of:

**0.9995923638343811 (approximately 99.96%).**

This is the best result obtained so far during the model optimization process.

### Model Output

Once optimization is complete, the best-performing model is automatically evaluated and saved.

The resulting files are stored in:

```text
backend/
└── models/
    ├── model_trained.pt
    ├── bestModelParams.pt
    ├── trial_1.pt
    ├── trial_2.pt
    └── ...
```

- **`model_trained.pt`** – The best-performing trained model selected during optimization.
- **`bestModelParams.pt`** – Stores the parameters of the best-performing model.
- **`trial_<number>.pt`** – Model checkpoints saved from individual optimization trials.