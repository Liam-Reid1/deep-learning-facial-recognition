
# FacialRec: Face Recognition under Lighting Changes and Occlusion (Group 13)

A pretrained ResNet-18 with a 28-way output (one per person) vs a PCA/eigenfaces baseline on
Extended Yale B (Cropped, Full). Research question: does targeted augmentation (random brightness
+ rectangle occlusion) improve recognition under hard conditions without hurting clean accuracy?
Open a terminal in the repository root and run `cd pytorch/vision`. Use that
folder for all commands below.

## Install Python dependencies

For a CPU run, install PyTorch and torchvision together, then install the other dependencies:

```bash
python -m pip install torch torchvision
python -m pip install scikit-learn matplotlib pillow numpy kagglehub
python -c "import torch, torchvision, sklearn; print('Imports OK')"
```

For GPU training, use a PyTorch and torchvision installation that matches your GPU
environment. Add `--device cpu` to the ResNet commands to explicitly run on CPU.

## Run the demo with saved weights

1. Download [the augmented ResNet-18 checkpoint (epoch 10)](https://drive.google.com/file/d/1todgteZc9O9VQdLv_T6t_T1YV5lOVwO8/view?usp=sharing).
2. Save it as `experiments/augmented_shared/best.pth.tar` inside `pytorch/vision`, beside the run's `params.json`.
3. From `pytorch/vision`, run the command below with the project dependencies installed. Replace the example path with a local held-out Yale B photo.

```powershell
python predict.py --image "C:\path\to\validation_photo.pgm" --model_dir experiments/augmented_shared --device cpu
```

The script prints the predicted identity and model score, then saves an annotated `.pred.png` next to the input photo. Once the model and photo are available locally, the demo runs offline and requires no training.
## Run the PCA baseline on one photo

Download the fitted PCA model and save it as `experiments/pca/pca_model.joblib`
inside `pytorch/vision`. Load only the `.joblib` file provided by the project team.

From `pytorch/vision`, run the command below with the project dependencies installed.
Replace the example path with a local held-out Yale B photo.

```powershell
python predict_pca.py --image "C:\path\to\validation_photo.pgm" --model experiments/pca/pca_model.joblib
```

The command prints the predicted identity. It uses the saved PCA transform and
nearest-neighbour classifier, so it runs offline on CPU without fitting again.

To verify the result, use a validation photo and compare the predicted identity
with the `predicted_identity` in the matching `clean` row of
`experiments/pca/predictions_val.csv`.

### Recreate the fitted PCA model

With the shared split manifest at `data/yaleb/split_manifest.json`, run:

```powershell
python pca_baseline.py --data_dir data/yaleb --model_dir experiments/pca --split val --save-model
```

This fits PCA and the nearest-neighbour classifier on the training photos, evaluates
them on the validation photos, and writes `experiments/pca/pca_model.joblib`.
Keep the fitted model file outside Git. 

## Optional synthetic smoke test

```bash
python make_toy_dataset.py --output_dir data/toy_raw
python build_dataset.py --data_dir data/toy_raw --output_dir data/toy
python train.py --data_dir data/toy --model_dir data/toy_run --device cpu
python evaluate.py --data_dir data/toy --model_dir data/toy_run --split val --device cpu
python predict.py --image data/toy_raw/yaleB11/yaleB11_P00A-000E+00.pgm --model_dir data/toy_run --device cpu
```

Before running the commands, create the folder `data/toy_run` and copy
`experiments/toy/params.json` into it. The toy configuration runs one epoch
without downloading pretrained weights. Its images are synthetic squares for
checking setup. Project experiments use Extended Yale B.

## Prepare Extended Yale B

```bash
python build_dataset.py --output_dir data/yaleb            # downloads via kagglehub (cached)
python build_dataset.py --data_dir RAW_DIR --output_dir data/yaleb   # or use a local copy
```

This checks every file (labels from filenames such as `yaleB11_P00A+000E+00.pgm`, sizes,
unreadable files, duplicates; the 252 `_Ambient` images have no light direction and are skipped)
and writes `data/yaleb/split_manifest.json`: a reproducible 70/15/15 split stratified by person,
so every identity appears in train, val and test. Images are not copied.

## Compare the models on validation

Build the manifest once and pass its folder to every command. If you already
created `data/yaleb/split_manifest.json`, reuse it. Paths inside this manifest
point to the raw images on the machine where you built it.

```bash
python pca_baseline.py --data_dir data/yaleb --model_dir experiments/pca --split val
python train.py --data_dir data/yaleb --model_dir experiments/base_model
python train.py --data_dir data/yaleb --model_dir experiments/augmented
python evaluate.py --data_dir data/yaleb --model_dir experiments/base_model --split val
python evaluate.py --data_dir data/yaleb --model_dir experiments/augmented --split val
```

If you already have a ResNet checkpoint from the same data split, place its
`best.pth.tar` in the matching experiment directory and use the evaluation
command directly. To keep an earlier run intact, create a fresh experiment folder
with a copy of its `params.json` and use that folder as `--model_dir`.

For each variant, open `robustness_val.json` in its experiment folder. ResNet
also produces `learning_curve.png` from the training history.
`python synthesize_results.py --parent_dir experiments` summarizes the ResNet
checkpoint metrics on original validation images.

After selecting the final model using validation, run its evaluation command with
`--split test`. For single-image ResNet inference, use the run folder containing
your saved checkpoint:

```bash
python predict.py --image path/to/held_out_face.pgm --model_dir experiments/augmented --device cpu
```

`evaluate.py` and `pca_baseline.py` score six fixed conditions (`clean`, `dark`, `bright`,
`occ_eyes`, `occ_mouth`, `occ_left_half`) and write `robustness_<split>.json` (accuracy overall,
per lighting subset 1-5, per pose, per person), `accuracy_vs_illumination_<split>.png` and
`confusion_clean_<split>.png`. Compare `experiments/base_model` with `experiments/augmented`
to answer the research question.

`python search_hyperparams.py --parent_dir experiments/learning_rate` sweeps the learning rate.

## Where things live

- `model/data_loader.py`: manifest loading, preprocessing, augmentation, robustness conditions.
- `model/net.py`: ResNet-18 with global average pooling and a 28-way FC layer.
- `train.py` / `evaluate.py` / `predict.py`: training with validation checkpointing, test evaluation,
  single-image prediction (saves `<image>.pred.png` with the identity drawn on it).
- `pca_baseline.py`: eigenfaces + 1-nearest-neighbour.
- `experiments/*/params.json`: one configuration per run.
