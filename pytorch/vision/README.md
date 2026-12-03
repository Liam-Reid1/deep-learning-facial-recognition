# FacialRec — Face Recognition under Lighting Changes and Occlusion

ARTE 4110U · Group 13

FacialRec compares PCA with 1-nearest-neighbour classification against a pretrained
ResNet-18 fine-tuned to recognize 28 known identities in cropped Extended Yale B
images. The project asks whether training with randomized brightness and rectangular
erasing improves recognition under difficult lighting or partial occlusion while
keeping accuracy high on the original images.

**For grading:** Follow Sections 1–3 to run the saved ResNet-18 on a validation
photo. The commands find the photo automatically. The only manual download is the
linked ResNet checkpoint. Full training is optional.

## 1. Set up the environment

Open PowerShell in the repository root and enter the vision folder:

```powershell
cd .\pytorch\vision
```

Run all remaining commands from this folder. Install the dependencies in your
preferred Python environment:

```powershell
python -m pip install torch torchvision
python -m pip install scikit-learn matplotlib pillow numpy kagglehub joblib
python -c "import torch, torchvision, sklearn, PIL, matplotlib, kagglehub, joblib; print('Imports OK')"
```

The demo runs on CPU. For GPU training, install a CUDA-enabled PyTorch and
torchvision build compatible with your machine, then use `--device cuda`.

If you use a virtual environment, activate it first or replace `python` in the
commands with the path to its Python executable.

## 2. Prepare Extended Yale B

The following command downloads Extended Yale B through KaggleHub or reuses its
cached copy, then creates a manifest with the local image paths.

```powershell
if (-not (Test-Path -LiteralPath '.\data\yaleb\split_manifest.json')) {
    python build_dataset.py --output_dir data/yaleb --seed 4110
}
```

The manifest records a reproducible 70/15/15 image split stratified by identity.
All 28 identities are represented in training, validation, and test. The reported
split contains 11,289 training, 2,419 validation, and 2,420 test images.

## 3. Run the demos

### Select a validation photo

After preparing the dataset, run the following in PowerShell:

```powershell
$manifest = Get-Content .\data\yaleb\split_manifest.json -Raw | ConvertFrom-Json
$sample = $manifest.splits.val[0]
Write-Host "Expected identity: $($sample.subject)"
```

The manifest supplies the image path automatically. Keep using the same terminal
so `$sample` is available for both demos.

### Augmented ResNet-18

1. Download the [selected augmented ResNet-18 checkpoint from epoch 10](https://drive.google.com/file/d/1todgteZc9O9VQdLv_T6t_T1YV5lOVwO8/view?usp=sharing).
2. Move the downloaded file into `experiments/augmented_shared/` and make sure
   its filename is `best.pth.tar`. The folder already includes `params.json`.
3. Run single-image inference and open the annotated result:

```powershell
$result = python predict.py --image "$($sample.path)" --model_dir experiments/augmented_shared --device cpu | ConvertFrom-Json
$result | Format-List identity, probability, labelled_image
Write-Host "Expected: $($sample.subject) | Predicted: $($result.identity) | Match: $($result.identity -eq $sample.subject)"
Invoke-Item -LiteralPath $result.labelled_image
```

The script saves an annotated `.pred.png` beside the input photo. The displayed
probability is the model's score for that prediction. Once the photo and checkpoint
are available locally, inference runs offline without retraining.

### PCA baseline (optional)

The command below creates the fitted PCA file on the first run, then predicts
the identity of the same validation photo. PCA fits on the training split and
runs on CPU. Later runs reuse the local file.

```powershell
$pcaRun = '.\data\pca_demo'
$pcaModel = Join-Path $pcaRun 'pca_model.joblib'
if (-not (Test-Path -LiteralPath $pcaModel)) {
    New-Item -ItemType Directory -Force -Path $pcaRun | Out-Null
    Copy-Item .\experiments\pca\params.json $pcaRun
    python pca_baseline.py --data_dir data/yaleb --model_dir $pcaRun --split val --save-model
}
if (Test-Path -LiteralPath $pcaModel) {
    python predict_pca.py --image "$($sample.path)" --model $pcaModel
}
```

## 4. Reproduce the validation experiments

This section is for reproducing the reported experiments. For single-photo inference, use Section 3.
Use the same `data/yaleb/split_manifest.json` for PCA and both ResNet variants.

### Fit PCA and evaluate on validation

```powershell
python pca_baseline.py --data_dir data/yaleb --model_dir experiments/pca --split val --save-model
```

This fits the 150-component PCA transform and 1-nearest-neighbour classifier on
the training images, scores the validation images, and writes
`experiments/pca/pca_model.joblib`.

Generate the PCA learning curve with:

```powershell
python pca_baseline.py --data_dir data/yaleb --model_dir experiments/pca --split val --learning-curve
```

The curve measures validation accuracy as the training-set size increases while
keeping the validation images and PCA component count fixed. The command saves
`pca_learning_curve.png` and `pca_learning_curve.json`.

### Train and evaluate both ResNet variants

Create fresh run directories using the configurations for the reported runs.
If these reproduction folders already contain a run, choose new folder names.

```powershell
New-Item -ItemType Directory -Path .\experiments\repro_base, .\experiments\repro_augmented
Copy-Item .\experiments\base_model_shared\params.json .\experiments\repro_base\params.json
Copy-Item .\experiments\augmented_shared\params.json .\experiments\repro_augmented\params.json

python train.py --data_dir data/yaleb --model_dir experiments/repro_base
python train.py --data_dir data/yaleb --model_dir experiments/repro_augmented

python evaluate.py --data_dir data/yaleb --model_dir experiments/repro_base --restore_file best --split val
python evaluate.py --data_dir data/yaleb --model_dir experiments/repro_augmented --restore_file best --split val
```

Training saves the best checkpoint and epoch history in each run directory. The
controlled comparison uses the two ResNet runs to measure the effect of the
combined brightness-and-erasing augmentation. PCA provides the classical baseline.

| Reported run | Evidence directory |
| --- | --- |
| PCA + 1-nearest neighbour | `experiments/pca` |
| ResNet-18 without augmentation | `experiments/base_model_shared` |
| ResNet-18 with augmentation | `experiments/augmented_shared` |

### Read the evaluation outputs

The evaluators score six conditions: `clean`, `dark`, `bright`, `occ_eyes`,
`occ_mouth`, and `occ_left_half`. `clean` means the original image without any
additional evaluation transform.

| Output | Contents |
| --- | --- |
| `robustness_<split>.json` | Top-1 accuracy (`accuracy`), top-3 accuracy, macro-F1, worst lighting-subset accuracy, and subgroup results |
| `predictions_<split>.csv` | One prediction per image and condition, with the true label, predicted label, and correctness |
| `accuracy_vs_illumination_<split>.png` | Accuracy by original lighting subset |
| `confusion_clean_<split>.png` | Confusion matrix for original images |
| `learning_curve.png` | ResNet learning curves from the training history |

Use `--split val` to compare all three variants. For error analysis, match the two
ResNet prediction CSVs by `image_id` and `condition` to compare their predictions
on the same input.

## 5. Evaluate the selected model on test

The final model was selected using validation results. The reported test results
use the selected augmented ResNet checkpoint from epoch 10. To reproduce those
results, download the checkpoint from Section 3 and run:

```powershell
python evaluate.py --data_dir data/yaleb --model_dir experiments/augmented_shared --restore_file best --split test --device cpu
```

The test outputs are written to `experiments/augmented_shared`. Use validation
results for model comparisons and the selected checkpoint for final test reporting.

## Optional checks and experiments

### Synthetic smoke test

Run these commands in a fresh workspace or use unused `data/toy*` folder names:

```powershell
python make_toy_dataset.py --output_dir data/toy_raw
python build_dataset.py --data_dir data/toy_raw --output_dir data/toy
New-Item -ItemType Directory -Path .\data\toy_run
Copy-Item .\experiments\toy\params.json .\data\toy_run\params.json
python train.py --data_dir data/toy --model_dir data/toy_run --device cpu
python evaluate.py --data_dir data/toy --model_dir data/toy_run --split val --device cpu
python predict.py --image data/toy_raw/yaleB11/yaleB11_P00A-000E+00.pgm --model_dir data/toy_run --device cpu
```

The toy configuration runs one epoch without downloading pretrained weights. It
uses synthetic images to check the pipeline. The reported experiments use
Extended Yale B.

### Validation summary and learning-rate sweep

```powershell
python synthesize_results.py --parent_dir experiments
python search_hyperparams.py --parent_dir experiments/learning_rate
```

The summary collects ResNet checkpoint metrics on original validation images.
The learning-rate sweep launches additional training runs.

## Repository layout

| File or directory | Purpose |
| --- | --- |
| `build_dataset.py` | Acquire or scan images and create the split manifest |
| `model/data_loader.py` | Load images and apply preprocessing, augmentation, and evaluation transforms |
| `model/net.py` | Define the ResNet-18 model and 28-class output layer |
| `pca_baseline.py` | Fit and evaluate PCA, save the fitted model, and generate the PCA learning curve |
| `train.py` | Train ResNet and save checkpoints and epoch metrics |
| `evaluate.py` | Evaluate a ResNet checkpoint and export metrics, plots, and predictions |
| `predict.py` / `predict_pca.py` | Run single-image inference with the saved models |
| `experiments/*/params.json` | Record run settings, including random seeds |

Keep datasets, machine-specific manifests, virtual environments, and large model
artifacts outside Git.
