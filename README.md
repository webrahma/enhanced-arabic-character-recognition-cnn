# Arabic Handwritten Letter Classification: Paper Reimplementation, Baseline and Improved CNN

TensorFlow/Keras reimplementation of **Wagaa, Kallel & Mellouli (2022), "Improved Arabic Alphabet Characters Classification Using Convolutional Neural Networks (CNN)", *Computational Intelligence and Neuroscience*, 2022, 1-16**, trained on a **different public dataset (AHAWP)**, compared with a simple **MLP baseline** and with our own **improved CNN**.

- Paper (open access): https://pmc.ncbi.nlm.nih.gov/articles/PMC8767385/
- Paper DOI: https://doi.org/10.1155/2022/9965426
- Paper dataset (AHCD, 28 classes): https://data.mendeley.com/datasets/2h76672znt/1 is **not** AHCD. AHCD is the Arabic Handwritten Characters Dataset (16,800 images, 28 classes, 60 participants) used by the paper. Download it from its public source (Kaggle: `mloey1/ahcd1`) and attach it to the Kaggle notebook.
- Our dataset (AHAWP, isolated alphabets): https://data.mendeley.com/datasets/2h76672znt/1 (DOI 10.17632/2h76672znt.1, licence CC BY-NC 3.0)
- Repository: https://github.com/webrahma/enhanced-arabic-character-recognition-cnn

> Team: **College Team**. Course: Deep Learning. Report: `Final_Report_Arabic_Handwriting_CNN_FINAL.pdf`. Slides: `Arabic_Handwriting_CNN_Presentation_Live.pptx`.

---

## 1. What this project does

1. **Reproduces the paper's CNN** (2 x Conv16, MaxPool, 2 x Conv32, MaxPool, Dense 128/64, ELU, dropout 0.6, Adam 0.001, batch 16, 40 epochs) in TensorFlow/Keras.
2. **Applies it to a new public dataset (AHAWP)** that belongs to the same task (isolated Arabic letter recognition).
3. **Trains a simple MLP baseline** with concepts from the course.
4. **Proposes an improved CNN** (batch normalisation, GlobalAveragePooling, L2, in-model augmentation, Nadam, learning-rate schedule).
5. **Runs the improved CNN on the paper's own dataset (AHCD)** for a like-for-like comparison with the paper's published numbers.
6. Compares everything in one table and explains the differences.

The task is isolated letter classification, not OCR of words or sentences.

---

## 2. Final results

All numbers are real outputs of the notebooks and of `train_improved_2.py`. The multi-seed rows are the **mean over seeds**. No seed was chosen using the test set, and no model was tuned on test errors. The test split was read once per model.

### 2.1 AHCD (paper's dataset, 28 classes, official test = 3,360)

| Model | Seeds | Val acc | Test acc | Std (test) | Note |
|---|---|---|---|---|---|
| Paper (published, no augmentation) | - | - | 96.66% / 96.73% | - | Adam / Nadam |
| Paper (published, best) | - | - | 98.48% | - | rotation + shift augmentation |
| Paper CNN (our reimplementation) | 3 | 91.68% | 92.62% | 0.38 pp | no augmentation |
| Improved CNN, first run (folder 04 notebook) | 3 | 97.69% | 97.89% | 0.21 pp | 85% of the training set |
| **Improved CNN 2 (final)** | 5 | 98.26% (1 seed) | **98.50%** | 0.09 pp | seeds: 98.51 / 98.60 / 98.51 / 98.33 / 98.54 |
| **Ensemble of the 5 final models** | 5 | - | **98.63%** | - | used by the demo |

The final models keep the improved CNN architecture and change the training: rotation 10 deg and shift 1 px without zoom, Nadam, batch 16, 60 epochs with a cosine learning-rate schedule, all 13,440 training images. The settings were chosen on validation among three runs (97.67% first settings, 98.02% stronger augmentation, **98.26%** selected).

A single model is level with the paper's best (+0.02 pp, under one test image; 4 of 5 seeds above it). The ensemble is +0.15 pp (about 5 images) above it, and an ensemble is not the same thing as the paper's single model.

### 2.2 AHAWP (our dataset, 18 classes, test = 2,211)

| Model | Seeds | Val acc | Test acc | Note |
|---|---|---|---|---|
| Baseline MLP | 1 | 86.93% | 88.87% | macro F1 0.8881 |
| Paper CNN (folder 02, seed 42) | 1 | 86.30% | 84.62% | macro F1 0.8467 |
| Paper CNN (folder 03) | 3 | 84.98% | 83.72% | std 0.75 pp |
| **Improved CNN (ours)** | 3 | 98.09% | **98.03%** | std 0.06 pp |

Optimizer selection for the improved CNN on AHAWP was done on **validation only**: Adam 97.74% vs Nadam 98.33% (seed 42), so Nadam was chosen.

### 2.3 Honest notes

- The **MLP (88.87%)** and the **paper CNN (83.72% mean)** do **not** reach 90% on AHAWP. The real numbers are reported as they are.
- Our reproduction of the paper CNN on AHCD (92.62%) is about 4 pp below the paper's no-augmentation result (96.66%). Likely cause (not proven): the paper does not specify dense-layer widths, so 128/64 were assumed.
- The split is **image-level and stratified, not writer-independent**. Handwriting from the same writer can appear in train and test, so the numbers do not measure generalisation to unseen writers.
- Some earlier test results were seen during development; the official AHCD test set was read in folder 01, in folder 04 and again for the final Improved CNN 2 models, so it is not an untouched test set.
- AHAWP is reduced to the **18 `_regular` letter classes** (14,740 images). This is not a full 28-letter classifier.
- Retrained runs are new experiments; their numbers differ slightly from earlier runs and each run's real numbers are recorded separately.

---

## 3. Datasets

| Item | AHCD (paper) | AHAWP (ours) |
|---|---|---|
| Full name | Arabic Handwritten Characters Dataset | Arabic Handwritten Alphabets, Words and Paragraphs Per User |
| Source | Kaggle `mloey1/ahcd1` | https://data.mendeley.com/datasets/2h76672znt/1 |
| Writers | 60 | 82 |
| Images | 16,800 | 53,199 isolated-alphabet images (14,740 used) |
| Classes | 28 | 65 variations in the original; **18** `_regular` classes used |
| Image size used | 32x32x1 | 64x64x1 |
| Split | official 13,440 train / 3,360 test; 15% of train held out for validation | stratified 70/15/15 = 10,318 / 2,211 / 2,211 |
| Seed | 42 | 42 |

AHAWP classes used: `ain, alif, beh, dal, feh, heh, jeem, kaf, lam, meem, noon, qaf, raa, sad, seen, tah, waw, yaa`.

AHAWP file names follow `user<ID>_<letter>_<form>_<number>.png`. Only folders ending in `_regular` are used.

---

## 4. Preprocessing

**AHAWP** (original images are not downscaled first):

1. Load as grayscale, scale to [0, 1].
2. Find the ink bounding box (gray < 0.95) and crop it with a 1 px border. Dots are kept.
3. Invert to ink = 1, `resize_with_pad` to 52x52, pad 6 px on each side to a 64x64 canvas, invert back.
4. Inversion is applied inside the model (`Rescaling 1-x` for the MLP).

**AHCD**: 32x32x1, scaled to [0, 1], no cropping.

A sample of original images next to their crops is on slide 6 of the presentation.

---

## 5. Models

### 5.1 Paper CNN

```
Input (H x W x 1)
-> Conv2D 16 (3x3, same, ELU) x2 -> MaxPool 2x2
-> Conv2D 32 (3x3, same, ELU) x2 -> MaxPool 2x2
-> Flatten
-> Dense 128 (ELU) -> Dropout 0.6
-> Dense 64  (ELU) -> Dropout 0.6
-> Dense N (softmax)
```

### 5.2 Baseline MLP (AHAWP)

```
Input 64x64x1 -> Rescaling (1-x) -> Flatten
-> Dense 256 + LeakyReLU(0.1) + Dropout 0.3 (L2 1e-4)
-> Dense 128 + LeakyReLU(0.1) + Dropout 0.2 (L2 1e-4)
-> Dense 18 (softmax)
```
Light augmentation. Trained in two stages: phase 1 (80 epochs, lr 3e-4), then a continuation (60 epochs, lr 1.875e-5); the checkpoint with the best validation score is selected.

### 5.3 Improved CNN

```
Input -> 3 blocks (32 / 64 / 128 filters)
   each block: 2 x [Conv3x3 + L2 1e-4 + BatchNorm + ReLU] -> MaxPool -> Dropout 0.25
-> GlobalAveragePooling
-> Dense 128 (L2) + Dropout 0.3
-> Dense N (softmax)
```
In-model augmentation: rotation 15 deg (AHAWP) / 10 deg (AHCD), translation 2 px / 1 px, zoom 0.1 (AHAWP only in the final models), no flips.

### 5.4 Hyperparameters

| Setting | Paper | Paper CNN (ours) | MLP | Improved CNN |
|---|---|---|---|---|
| Optimizer | Adam / Nadam | Adam | Adam | Nadam (chosen on validation) |
| Learning rate | 0.001 | 0.001 | 3e-4, then 1.875e-5 | 0.001 with ReduceLROnPlateau (x0.5, patience 3, min 1e-6) |
| Batch size | 16 | 16 | - | 32 |
| Max epochs | 40 | 40 | 80 + 60 | 80 |
| Early stopping | - | val_loss, patience 6, restore best | val-based selection | val_loss, patience 12, restore best |
| Dropout | 0.6 | 0.6 | 0.3 / 0.2 | 0.25 (blocks), 0.3 (dense) |
| Loss | cross-entropy | sparse cross-entropy | sparse cross-entropy | sparse cross-entropy |
| Input | 32x32 | 32x32 (AHCD), 64x64 (AHAWP) | 64x64 | 32x32 (AHCD), 64x64 (AHAWP) |
| Seeds | - | 1, 2, 3 | 1 | 1, 2, 3 |

---

## 6. Deviations from the paper (documented)

- Input 64x64 on AHAWP instead of 32x32.
- Dense widths 128/64 assumed (the paper does not give them); `padding='same'`.
- Early stopping added; 15% of the AHCD training set held out as validation.
- Only the `_regular` AHAWP forms (18 classes).
- Sparse cross-entropy instead of one-hot categorical cross-entropy.
- MLP baseline uses augmentation and in-model inversion.
- Improved model changes architecture, optimizer, and augmentation, and uses a lighter augmentation on AHCD.

---

## 7. Repository layout

```
.
├── 01_original_paper_architecture_and_paper_dataset/  # paper CNN on AHCD: notebook, weights, report
├── 02-paper_architecture_on_ahawp_dataset_before_optimization/  # MLP baseline + paper CNN on AHAWP
├── 03_paper_architecture_optimization_on_ahawp_dataset/  # optimizer search + improved CNN on AHAWP (3 seeds)
├── 04_paper_architecture_improvement_on_paper_dataset/  # improved CNN vs paper CNN on AHCD (3 seeds) + final 5-seed models in improved_2/
├── app.py                                       # Gradio demo (cleanup, inference, UI)
├── test_preprocess.py                           # self-check for the demo preprocessing
├── requirements_ui.txt                          # demo dependencies
└── Final report (PDF), slides (PPTX), block diagram (JPEG)
```

The final AHCD models are reproduced with `train_improved_2.py` (or the notebook `5_improved_2_cnn_ahcd_train.ipynb`) in folder 04, see section 8. Each notebook is **standalone**: it contains all imports, functions and model definitions and trains and tests itself from scratch. The notebooks and their output files keep the older names `file1` to `file4` (for example `file4_summary.json`); they correspond to folders 01 to 04.

---

## 8. How to run (Kaggle)

1. Create a Kaggle notebook with a GPU.
2. Add the dataset(s) as input:
   - AHAWP isolated alphabets (`isolated_alphabets_per_alphabet`) for folders 02 and 03.
   - AHCD for folders 01 and 04.
3. Upload one notebook (Kaggle's upload box takes one file at a time) and run all cells in order.
4. Read the `FINAL TABLE` printed at the end.
5. Run the last (zip) cell to package the weights, curves and reports (for example `file4_package.zip`).

Tested environment: TensorFlow 2.21, 2 GPUs.

**Important**
- The test split is read **once per model**. Do not re-run the test cells; retraining is a new experiment and its numbers must be recorded as such.
- Model selection (optimizer, checkpoint) uses validation only.

### Local run

The notebooks are written for Kaggle paths. The final AHCD models train locally on CPU, with the CSV zip from https://github.com/mloey/Arabic-Handwritten-Characters-Dataset:

```bash
cd 04_paper_architecture_improvement_on_paper_dataset
python train_improved_2.py final --config paper --seed 1 --data <CSV zip>   # repeat for seeds 2..5
python train_improved_2.py report --config paper                            # writes improved_2/summary.json
```

---

## 9. Demo (Gradio)

`app.py` reads the 28 Arabic letters. It averages five seeds of the folder 04 improved CNN trained with `04_paper_architecture_improvement_on_paper_dataset/train_improved_2.py` (rotation 10 deg, shift 1 px, Nadam, batch 16, cosine learning rate, all 13,440 training images). Weights: `04_paper_architecture_improvement_on_paper_dataset/improved_2/final_paper_seed1..5/model.keras`.

On the raw AHCD test set these models reach 98.50% on average and 98.63% as an ensemble (`improved_2/summary.json`).

Uploads and drawings are first cleaned (background and frame removal, automatic inversion, hollow-letter filling, stroke width normalisation), then placed in the 32x32 AHCD layout, white ink on black, at four sizes because AHCD letter size varies. The page shows the resulting model input and class scores (not calibrated confidence).

The accuracies above and in section 2 are for the raw datasets. AHCD test images passed through the demo preprocessing as if they were uploads give 95.6%. The demo letter sizes and stroke width were tuned earlier on a third of those test images, so this is a demo check, not an unbiased test result.

## Run the Demo (Gradio UI)

The demo runs on CPU; no GPU is needed.

```bash
git clone https://github.com/webrahma/enhanced-arabic-character-recognition-cnn.git
cd enhanced-arabic-character-recognition-cnn
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements_ui.txt
python app.py                   # then open http://127.0.0.1:7860
python test_preprocess.py       # self-check
```

---

## 10. Limitations

- Image-level split: results do not prove generalisation to unseen writers.
- The AHAWP models know 18 letter groups only. The demo uses the 28-letter AHCD models and reads isolated letters only.
- Our paper-CNN reproduction on AHCD is below the paper. The claim against the paper's best holds clearly only for the 5-model ensemble, by a small margin (+0.15 pp).
- The MLP and the paper CNN do not reach 90% on AHAWP.

---

## 11. References

1. Wagaa, N.; Kallel, H.; Mellouli, N. (2022). *Improved Arabic Alphabet Characters Classification Using Convolutional Neural Networks (CNN).* Computational Intelligence and Neuroscience, 2022, 1-16. https://doi.org/10.1155/2022/9965426
2. AHAWP, Mendeley Data, Version 1. https://data.mendeley.com/datasets/2h76672znt/1 (DOI 10.17632/2h76672znt.1, CC BY-NC 3.0)
3. Course brief: Deep Learning Project (paper reimplementation on a different public dataset).

## 12. Licence

Code: for course use. The AHAWP data is licensed CC BY-NC 3.0; check the licence of AHCD before redistribution.
