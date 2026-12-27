# PCB Flaws Detection

A PyTorch-based machine learning project designed to classify defects in cropped PCB (Printed Circuit Board) images.
A trained model can be used through a small Flask API.


## Project Structure

All code lives in the `backend` directory.

| File | Purpose |
|---|---|
| `sort.py` | Reorganizes the downloaded dataset into one `images` and one `labels` folder, saves `manifest.csv` with the original file names and groups. `--inspect` checks the dataset for copies of the same photo. |
| `config.py` | Paths, number of classes, crop size, split ratios, the random seed and the grouping settings. |
| `preprocces.py` | Cuts defects out of the photos, splits the data by original photo, augmentation, `Standarize` layer. |
| `ResNet_classificator.py` | ResNet-34 implemented from scratch (no pretrained weights). |
| `train.py` | Training loop with early stopping and evaluation. |
| `optimize.py` | Optuna hyperparameter search, training and the final test of the best model. |
| `check_model.py` | Tests one or more models and draws plots, allows comparing models. |
| `check_prediction.py` | `ModelPredictionChecker` - runs a model over a whole PCB photo. |
| `gradcam.py` | Grad-CAM heatmap of a whole photo, sent by the API together with the prediction. |
| `serwer.py` | Flask API that serves the model. |
| `CustomCNN_Classifier.py` | Helper layers for the custom CNN (work in progress). |

## Environment Setup

The project needs **Python 3.12 or newer**.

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

> `requirements.txt` points to the CUDA build of PyTorch (`cu134`). If you have no NVIDIA GPU or this build does not fit your system, remove the `--extra-index-url` line to install the default PyTorch build.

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

The `train`, `val`, and `test` directories contain images and their corresponding label files. The labels are in YOLO format: one line per defect with the class id (6 classes, ids 0-5) and the bounding box (`class cx cy w h`, normalized to 0-1). A single photo can contain several defects.

For this project, we only need a single directory containing all images and a corresponding directory containing their labels.

To reorganize the dataset into the required structure, run:

```bash
python sort.py
```

Every image is paired with the label file of **the same name** and both get the same number (`<n>_pcb.jpg` and `<n>_pcb.txt`). The original `train`, `val` and `test` folders are left untouched, so the script is safe to run again.

Because the files are renamed, the script also saves `data/manifest.csv` (new name, original name, original split and **group**). The group identifies the original photo a file comes from, and it is used to split the data (see [Data Preparation](#data-preparation)).

### Copies of the same photo (important)

Some versions of this dataset contain many files made from one photo: rotated or brightened copies (`rotation_90_...`, `light_...`) and 600x600 tiles (`..._1_600`). If such copies land in both the training and the test set, the test score is too optimistic. Before training, check your files:

```bash
python sort.py --inspect
```

It prints how many names match the pattern, how many original photos there are, and how many of them are spread over more than one of the original `train`/`val`/`test` folders. The group is read from the file name with `GROUP_PATTERN` in `config.py`, which matches names such as `rotation_90_light_08_spurious_copper_10_1_600.jpg` (board `08`, defect `spurious_copper`, photo `10`) and cuts Roboflow suffixes (`_jpg.rf.<hash>`). If `--inspect` shows that your names are not matched and every file is its own group, adjust `GROUP_PATTERN`. `GROUP_LEVEL = "board"` in `config.py` keeps all photos of one physical board together, which is stricter, but there are only a few boards, so the validation and test sets get small and uneven.

## Data Preparation

The preparation is done automatically at the start of training (`preprocces.py`).

- **One sample per defect.** Every bounding box becomes its own sample: a 128x128 px crop (`CROP_SIZE` in `config.py`) centered on the defect, with the class of that defect. The window has a fixed size in the original photo, so the defect keeps its real scale. If a defect is bigger than the window, the window grows and the crop is resized down to 128x128.
- **Split per original photo.** Data is split into train / validation / test (75% / 15% / 10%, `config.py`) by the **group** from `manifest.csv`, so all crops, copies and tiles of one original photo land in the same split. Without `manifest.csv` the data is split per file (a warning is printed), so run `sort.py` first.
- **Augmentation.** Only the training set is augmented, in every epoch: random horizontal / vertical flips and 90 degree rotations. These do not change the class of a defect.
- **Standardization.** `Standarize` (per-channel mean and standard deviation computed on the training set) is the first layer of the model, so its values are saved in the checkpoint and used automatically at inference time.

## Model Optimization and Training

The project currently uses a **ResNet34** architecture, trained from scratch, to classify PCB defects.

The `optimize.py` script automatically trains and evaluates multiple model configurations to find the best-performing model.

During optimization, the script:

- Searches for the best `max_lr` (peak learning rate of the `OneCycleLR` scheduler, optimizer: NAdam).
- Tests various `weight_decay` configurations.
- Monitors the validation accuracy throughout training and keeps the best epoch of every trial.
- Uses early stopping (patience of 15 epochs). It is switched off during the learning rate warm-up (the first 30% of the epochs, `RAISE_LR` in `config.py`).
- Selects the best trial by validation accuracy and checks it on the test set.

### Running Optimization

Execute the following command from the `backend` directory:

```bash
python optimize.py --epochs <number> --trials <number>
```

**Arguments:**

| Argument | Description |
|---|---|
| `--epochs` | Maximum number of training epochs per trial (default: 100). |
| `--trials` | Number of different configurations to evaluate (default: 10). |

### Current Model Performance

The best-performing ResNet34 model (trained from scratch) currently achieves a test set accuracy of:

**98.00%** (macro F1 0.9803, balanced accuracy 0.9807).

Measured with `check_model.py` on defect crops, with the data split by original photo (see [Data Preparation](#data-preparation)):

| Split | Defects (n) | Loss | Accuracy | Balanced accuracy | Macro F1 |
|---|---:|---:|---:|---:|---:|
| train | 12153 | 0.0010 | 0.9999 | 0.9999 | 0.9999 |
| valid | 2445 | 0.0381 | 0.9918 | 0.9912 | 0.9914 |
| test | 1650 | 0.0684 | 0.9800 | 0.9807 | 0.9803 |

How to read it:

- The test split is the final result. The validation split was used to pick the best epoch and trial, so it is slightly optimistic.
- The gap between training and validation accuracy is small (0.8 pp), so the overfitting is mild. The loss differs more (0.001 on train vs 0.038 on validation), because the model is far more confident on data it has seen.
- Balanced accuracy is almost equal to accuracy, so no class is neglected in favor of a dominant one.
- With 1650 test defects, 98.0% means about 33 mistakes, and the uncertainty is roughly +/-0.7 pp (more in practice, because crops from one photo are similar). Differences smaller than that between runs or models are not meaningful.
- These numbers are for crops centered on a defect, not for whole PCB photos. See [Known Limitations](#known-limitations).

### Model Output

Once optimization is complete, only the best trial is kept and evaluated. The resulting files are stored in:

```text
backend/
└── models/
    ├── model_trained.pt
    ├── bestModelParams.pt
    └── resnet.pt
```

- **`model_trained.pt`** - The best-performing trained model selected during optimization (weights together with the standardization layer).
- **`bestModelParams.pt`** - The hyperparameters (`max_lr`, `weight_decay`) of the best trial.
- **`resnet.pt`** - The model loaded by the API (`serwer.py`). To serve a newly trained model, copy `model_trained.pt` over it.
- `trial_<number>.pt` - Temporary checkpoints of the individual trials. They are deleted at the end of optimization (except the best one, which becomes `model_trained.pt`) and are ignored by git.

## Evaluating and Comparing Models

`check_model.py` loads one or more checkpoints, evaluates them on the train, validation and test splits and saves plots and a `metrics.json` file. The same photos are used as during training (the split depends on `SEED` in `config.py`).

```bash
# one model
python check_model.py --models models/model_trained.pt

# compare models
python check_model.py --models models/resnet.pt models/other.pt --names resnet other

# more options
python check_model.py --models models/resnet.pt --main-split valid --errors 24 --check-duplicates
```

**Arguments:**

| Argument | Description |
|---|---|
| `--models` | One or more checkpoints (`.pt`). More than one model gives comparison plots. |
| `--names` | Names of the models used in the plots (default: file names). |
| `--arch` | Architecture of the models (one value for all or one per model). Add your own models to `ARCHS` in `check_model.py`. |
| `--splits` | Splits to evaluate: `train`, `valid`, `test` (default: all). |
| `--main-split` | Split used for the confusion matrix, per-class recall and the errors plot (default: `test`). |
| `--class-names` | Names of the 6 classes. |
| `--errors` | How many misclassified crops to draw (default: 16, `0` = none). |
| `--out` | Output folder (default: `check_results`). |
| `--check-duplicates` | Looks for identical crops in different splits. |
| `--show` | Also opens the plots in windows. |

Results: a confusion matrix and the most confident mistakes for every model, a comparison of accuracy per split (a large gap between train and validation/test means overfitting), and a comparison of recall per class.

## Running the API

The API loads `models/resnet.pt`, so run it from the `backend` directory:

```bash
python serwer.py
```

It starts the Flask development server (by default on `http://127.0.0.1:5000`).

### `POST /resnet_prediction`

Send the photo as the **raw request body** (not as a multipart form):

```bash
curl -X POST --data-binary @path/to/photo.jpg http://127.0.0.1:5000/resnet_prediction
```

Response:

```json
{"predicted_class": 2, "predicted_confidence": 0.96, "patch_index": 40, "gradcam": "data:image/jpeg;base64,..."}
```

`gradcam` is the photo with the Grad-CAM heatmap of the predicted class on it (red = the places that made the model choose this class). It is a data URL, so on the frontend it can be used directly: `<img src={data.gradcam} alt="Grad-CAM" />`. The scale is relative to the photo (the hottest place is red), and the image has the same size as the uploaded photo.

An empty body returns status `400`.

A browser may call the API from another address only if the API allows it. `serwer.py` allows `http://localhost:3000` (the Next.js dev server). If the frontend runs elsewhere, set the `FRONTEND_ORIGIN` environment variable before starting the server.

### How the prediction is made

`ModelPredictionChecker` (`check_prediction.py`) cuts the whole photo into overlapping 128x128 px patches (stride 32 px), classifies every patch and returns the class of the patch with the highest softmax probability.

- `predicted_class` - the class (0-5) of the best patch.
- `predicted_confidence` - the softmax probability (0-1) of that class for the best patch.
- `patch_index` - the index of the best patch (row by row: `row = index // patches_per_row`, `column = index % patches_per_row`, where `patches_per_row = (width - 128) // 32 + 1`; the patch's top-left corner is at `x = column * 32`, `y = row * 32`). It is the starting point for drawing the bounding box.

## Known Limitations

- The model was trained only on crops centered on a defect and has **no "no defect" class**. When the API runs over a whole photo, it always returns the best-scoring patch, even on a clean board or a background patch.
- For the same reason the Grad-CAM heatmap can light up a clean background: a hot background is a false alarm of the model, not a defect. Adding "no defect" crops to the training data is the fix.
- The API returns a single prediction per photo and no bounding boxes yet.
- Photos smaller than 128 px in any dimension are not supported by the API.
- The split by original photo depends on the file names (`GROUP_PATTERN` in `config.py`). If the names do not contain the original photo (for example they were replaced by random ones), copies of one photo cannot be recognized and can still land in different splits. Check it with `python sort.py --inspect`. `check_model.py --check-duplicates` finds identical crops, but not slightly changed ones. For an honest result, also test the model on photos that are not from the dataset.