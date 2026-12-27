# LeafSense — one-command plant disease AI

## Start it

From this folder, run:

```bash
python3 run_app.py
```

The launcher creates an isolated Python 3.11 environment, installs dependencies, starts the local Flask server, and opens a Google Chrome tab at `http://127.0.0.1:5000`. On first launch, the app downloads the public three-class Plant Disease Recognition dataset and trains the CNN in the background. The browser shows training progress. Keep Terminal open while using it. Stop with Control+C.

## Model

The model follows the original uploaded notebook's three classes (Healthy, Powdery, Rust), 225×225 RGB inputs, pixel scaling to [0,1], and CNN layers (32-filter convolution, pooling, 64-filter convolution, pooling, flatten, dense 64, three-class softmax). Training uses augmentation, validation, early stopping, and a separate test split. A report is saved as `training_report.json`.

## First-run requirements

- macOS with Python 3.11 or 3.12 available as `python3.11` / `python3.12` (or install from https://www.python.org/downloads/macos/).
- Internet access for package installation and public Kaggle dataset download. Kaggle may require account authentication depending on access policy.
- First launch takes longer because it installs TensorFlow and trains the model. Later launches reuse `model.h5`.

If Kaggle download fails, download the dataset manually from https://www.kaggle.com/datasets/rashikrahmanpritom/plant-disease-recognition-dataset and place its `Dataset` directory next to `run_app.py`. Expected split folders: `Train`, `Validation`, `Test`, each containing `Healthy`, `Powdery`, `Rust` (nested duplicate split names are also supported). Then rerun `python3 run_app.py`.

This is an educational classifier, not a substitute for expert plant diagnosis.


## Disk-space note (important)
TensorFlow and the image dataset require substantial temporary storage. Keep at least 3 GB free before first training; 5 GB or more is recommended. The trainer now checks free space first and avoids writing a second full model checkpoint to disk. If macOS previously reported `OSError: [Errno 28] No space left on device`, free space, quit the old LeafSense process with Control+C, then run `python3 run_app.py` again. The training report is written only after test evaluation finishes.
