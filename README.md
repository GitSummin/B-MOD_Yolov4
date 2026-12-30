# Bounding-Box Loss Functions for Multi-Scale Object Detection with YOLOv4

## 1. Overview

This repository contains a PyTorch implementation of YOLOv4 for training and evaluating object detectors with three losses on aerial images (DOTA) that contain objects of different sizes. It is based on [WongKinYiu/PyTorch_YOLOv4](https://github.com/WongKinYiu/PyTorch_YOLOv4).

| Loss | Name in the code | Box regression loss |
|---|---|---|
| IoU | `IoU` | Plain intersection over union (not GIoU, DIoU, or CIoU) |
| NW-SOD | `NWD` | Normalized Wasserstein distance, combined with plain IoU in the supplied setting |
| B-MOD | `BCD` | Transformed Bhattacharyya distance |

The network, target assignment, classification loss, data pipeline, and evaluation code are the same for all three. The losses differ in the box regression term, and B-MOD also uses a different objectness target (Section 4). The loss and the random seed are set by editing the source code (Sections 5 and 6); there are no command-line options for them.

```text
├── train.py                 training
├── test.py                  evaluation
├── detect.py                inference on images or video
├── cfg/                     network definitions; yolov4-pacsp.cfg is set up for six classes
├── data/                    dataset YAML files, class names, hyperparameters, sample images
├── models/                  network construction
├── utils/
│   ├── loss.py              the three losses, objectness targets, target assignment
│   ├── general.py           IoU functions, non-maximum suppression, helpers
│   ├── metrics.py           precision, recall, average precision
│   └── datasets.py          image and label loading, augmentation
├── requirements.txt
└── environment.yml
```

`utils/utils.py`, `utils/evolve.sh`, and `utils/gcp.sh` come from earlier YOLO repositories and are not used by the commands below.

## 2. Environment

The commands and package versions were checked with this environment:

| Component | Version |
|---|---|
| Operating system | Windows 11 |
| Python | 3.9.18 |
| PyTorch / TorchVision | 2.2.0 / 0.17.0 (CUDA 12.1 build) |
| NumPy / OpenCV | 1.26.3 / 4.9.0 |

All pinned packages are listed in `requirements.txt`. Installation on Linux has not been tested. The software versions of earlier experiments are not recorded in this repository.

```bash
conda env create -f environment.yml
conda activate tod
```

or, in an existing Python 3.9 environment:

```bash
pip install -r requirements.txt
```

A CUDA GPU is required for normal use: `detect.py` and the prediction plots drawn by `test.py`, and by `train.py` after its last epoch, call CUDA directly. `wandb` is optional; if it is installed, `train.py` logs to it.

## 3. Dataset Preparation

### Directory structure

Run all commands from the repository root. The dataset YAML files expect this layout:

```text
data/
├── S5_L1/        {train,val}/{images,labels}/
├── S3_L3/        {train,val}/{images,labels}/
├── S1_L5/        {train,val}/{images,labels}/
└── S1_L5_fixed/  {train,val}/{images,labels}/
```

The datasets are not included in this repository.

### Images and labels

Each image has a text file with the same name in the `labels` directory next to `images`. The loader finds it by replacing `images` with `labels` in the path, so no other directory in the path may be called `images`. Each line describes one object:

```text
class x_center y_center width height
```

Class indices start at 0. Coordinates are divided by the image width or height and lie between 0 and 1.

The loader stores parsed labels in a file named `labels.cache3` beside the `labels` directory. Delete this file after changing labels.

### Object-size compositions

`Sm_Ln` denotes a composition with a nominal ratio of *m* small-object classes to *n* large-object classes. Every composition has six classes, and the order below defines the class indices.

| Composition | Files in `data/` | Classes 0 to 5 | Train / validation images |
|---|---|---|---:|
| Small5:Large1 | `S5_L1.yaml`, `S5_L1.names` | bridge, small-vehicle, ship, storage-tank, harbor, helicopter | 1,410 / 458 |
| Small3:Large3 | `S3_L3.yaml`, `S3_L3.names` | ship, storage-tank, helicopter, large-vehicle, tennis-court, harbor | 1,467 / 533 |
| Small1:Large5 | `S1_L5.yaml`, `S1_L5.names` | storage-tank, large-vehicle, harbor, tennis-court, bridge, soccer-ball-field | 1,467 / 533 |
| Small1:Large5 | `S1_L5_fixed.yaml`, `S1_L5_fixed.names` | large-vehicle, harbor, soccer-ball-field, tennis-court, swimming-pool, storage-tank | 1,467 / 533 |

`S1_L5` and `S1_L5_fixed` have different classes and class orders and are not interchangeable. Evaluate a checkpoint with the YAML file used to train it. Both use the same images as `S3_L3` with their own labels.

### Dataset YAML

```yaml
train: data/S5_L1/train/images   # directory, or a text file listing image paths
val: data/S5_L1/val/images
test:                            # empty: no separate test split is defined

nc: 6
names: ['bridge', 'small-vehicle', 'ship', 'storage-tank', 'harbor', 'helicopter']
```

For another dataset, copy one of these files, set the paths, `nc`, and `names`, and create a matching `.names` file with one class per line. If the number of classes changes, also set `classes` in each `[yolo]` section of the network file and `filters = 3 × (classes + 5)` in the convolutional layer before it.

Always pass `--data` explicitly. The default, `data/dota.yaml`, contains four `names` entries, of which YAML keeps only the last, and that list does not match its Small5:Large1 paths.

## 4. Loss Functions

This section describes the supplied code, in which `bbox_iou()` returns the IoU. All losses are implemented in `utils/loss.py`. The call path is:

```text
train.py: train()
└── utils/loss.py: compute_loss(predictions, targets, model)
    ├── build_targets()         assigns labels to anchors and grid cells
    ├── the active block (Section 5)
    │   ├── Setting IoU   bbox_iou()                          (utils/general.py)
    │   ├── Setting NWD   wasserstein_loss() and bbox_iou()
    │   └── Setting BCD   bcd_loss()
    ├── BCEcls                  classification loss
    └── BCEobj                  objectness loss
```

`test.py` calls the same function during training to report validation losses.

Boxes are decoded as (x, y, w, h) in feature-map grid units, so distances are measured in grid cells of the respective output layer. In the formulas, p is the predicted box, t the target box, and g = `model.gr` = 0.5, set in `train.py`.

| Loss | Box term, averaged over assigned targets | Objectness target of assigned cells |
|---|---|---|
| IoU | 1 − IoU | (1 − g) + g · IoU |
| NW-SOD | (1 − g)(1 − NWD) + g(1 − IoU) | (1 − g) + g · IoU |
| B-MOD | L | exp(−L) |

Unassigned cells have an objectness target of 0.

**IoU.** `bbox_iou(..., CIoU=False)` returns the plain IoU. `bbox_iou()` also implements GIoU, DIoU, CIoU, EIoU, and ECIoU, but training does not use them. If two boxes do not overlap, the IoU box term has no gradient.

**NW-SOD.** `wasserstein_loss()` returns a similarity, not a loss:

```text
W² = (x_p − x_t)² + (y_p − y_t)² + ((w_p − w_t)² + (h_p − h_t)²) / 4
NWD = exp(−√(W²) / C),   C = 12.8 (grid units)
```

With g = 0.5, the box term is the mean of 1 − NWD and 1 − IoU, and the objectness target uses IoU, not NWD. Section 5 describes a second setting that contains no IoU term.

**B-MOD.** Each box is modelled as a Gaussian with mean μ = (x, y) and covariance Σ = diag(w², h²):

```text
Σ   = (Σ_p + Σ_t) / 2
D_B = ⅛ (μ_p − μ_t)ᵀ Σ⁻¹ (μ_p − μ_t) + ½ ln( det Σ / √(det Σ_p · det Σ_t) )
L   = ln(1 + D_B) / (τ + ln(1 + D_B)),   τ = 0.5
```

Two properties of the B-MOD objectness target follow from the code:

- It is exp(−L), computed from the transformed loss L, and not exp(−D_B). Because L is below 1, the target of an assigned cell always exceeds exp(−1) ≈ 0.368.
- It is not detached from the computation graph. The objectness loss therefore also contributes gradients to the predicted box. The IoU-based targets of the other two losses are detached.

Small constants (10⁻⁷ or 10⁻⁹) are added in the code for numerical stability.

**Total loss.** The box, objectness, and classification terms are summed over the three output layers and weighted by `box`, `obj`, and `cls` in the hyperparameter file. Objectness is additionally weighted by 4.0, 1.0, and 0.4 for the output layers in the order of the network file. `train.py` multiplies `cls` by (number of classes) / 18. The sum is multiplied by the batch size.

## 5. Selecting the Loss

The loss is selected by commenting and uncommenting code, as in the original experiments. Two files contain marked code: `utils/loss.py` and `utils/general.py`. Supplied state: IoU in both files.

### Settings

| Loss | Active block in `utils/loss.py` | Active lines in `utils/general.py` | Box loss | Objectness target |
|---|---|---|---|---|
| IoU | `Setting IoU` | `Setting IoU` | 1 − IoU | 0.5 + 0.5 · IoU |
| NW-SOD, with IoU | `Setting NWD` | `Setting IoU` | 0.5 (1 − NWD) + 0.5 (1 − IoU) | 0.5 + 0.5 · IoU |
| NW-SOD, NWD only | `Setting NWD` | `Setting NWD` | 1 − NWD | 0.5 + 0.5 · NWD |
| B-MOD | `Setting BCD` | `Setting IoU` | L | exp(−L) |

### Step 1: `utils/loss.py`, function `compute_loss()`

The function contains three blocks, each starting with `### Setting ... ###` and ending with `### ----------- ###`. A block is disabled by a line containing `'''` before and after it. Exactly one block must be active.

To select another loss, add `'''` lines around the IoU block and delete the two `'''` lines around the required block. Keep the indentation of 12 spaces. For B-MOD, the result is:

```python
            '''
            ### Setting IoU ###
            ...
            ### ----------- ###
            '''
            '''
            ### Setting NWD ###
            ...
            ### ----------- ###
            '''
            ### Setting BCD ###
            ...
            ### ----------- ###
```

If two blocks are active, both box losses are added and the later block overwrites the objectness target. If none is active, the box loss is zero. Neither case produces an error.

### Step 2: `utils/general.py`, function `bbox_iou()`

The first lines of `bbox_iou()` determine what the function returns. Supplied state:

```python
    box2 = box2.T ## Setting IoU ##
    # box1 = box1.T ## Setting NWD, BCD ##

    # return wasserstein_loss(box1, box2).to('cuda') ## Setting NWD ##
    # return bcd_loss(box1, box2).to('cuda') ## Setting BCD ##
```

For "NW-SOD, NWD only", change them to:

```python
    # box2 = box2.T ## Setting IoU ##
    box1 = box1.T ## Setting NWD, BCD ##

    return wasserstein_loss(box1, box2).to('cuda') ## Setting NWD ##
    # return bcd_loss(box1, box2).to('cuda') ## Setting BCD ##
```

- `bbox_iou()` is called only by the IoU and NWD blocks of `compute_loss()`. With the NWD lines active, the IoU block also computes the NWD-only loss, so restore the IoU lines before training with IoU.
- The BCD block does not call `bbox_iou()`. B-MOD gives the same result whichever lines are active.
- The BCD line is not needed for any loss in the table. It calls a different `bcd_loss()`, defined in `utils/general.py`, which returns an n × n tensor; combined with the IoU block, training stops with a shape error.
- The switched lines move the result to CUDA, so they require a GPU.
- Evaluation is not affected. Matching and NMS use other functions.

### Step 3: check and record the selection

The code does not write the selected loss to the output files. Include the loss in `--name`, and keep a copy of the edited `utils/loss.py` and `utils/general.py` with each run.

### Relation to earlier runs

The settings above describe what the supplied code computes. The comment state used for an individual earlier run was not recorded. Preserved training logs allow the following statements:

- The box losses logged for earlier NW-SOD runs with several seeds are consistent with 1 − NWD and too small for the setting with IoU. Use "NW-SOD, NWD only" to match them in this respect.
- The classification losses logged in the first epoch of the earlier runs with several seeds (about 0.03) are consistent with a scaling of `cls` by (number of classes) / 80. The supplied `train.py` uses (number of classes) / 18, in the line `hyp['cls'] *= nc / 18.`
- The option files of some B-MOD runs contain the entries `bcd_mode` and `bcd_tau`, which this version of `train.py` does not have.

The supplied code is therefore not confirmed to be the exact version used for those runs.

## 6. Random Seed

The seed is set by editing the source code. The call is in `train()` in `train.py`:

```python
    init_seeds(2 + rank)
```

`init_seeds()` in `utils/general.py` passes the value to `random.seed()`, `np.random.seed()`, and, through `init_torch_seeds()` in `utils/torch_utils.py`, `torch.manual_seed()`. This happens before the network is created, so the seed determines the initial weights as well as data order and augmentation.

`rank` is −1 for training without distributed data parallel. **The effective seed is therefore the number minus 1:** `2 + rank` gives seed 1, and `42 + rank` gives seed 41.

To repeat an experiment with several seeds, edit the number before each run and use a separate `--name`:

| Run | Edited line | Effective seed (single GPU) |
|---|---|---:|
| 1 | `init_seeds(42 + rank)` | 41 |
| 2 | `init_seeds(43 + rank)` | 42 |
| 3 | `init_seeds(44 + rank)` | 43 |

Do not edit the file while a run is starting. The seed is not written to the output files, so record it, for example in `--name`. The option files of earlier runs with several seeds list the values 42 to 46. They do not show whether `rank` was added to these values.

Runs on a GPU are not fully deterministic even with a fixed seed. For every effective seed except 0, `init_torch_seeds()` enables `cudnn.benchmark`.

## 7. Training

Select the loss (Section 5) and the seed (Section 6) in the source code first. The command does not select the loss; `--name` is only a label. The commands are written on one line for Anaconda Prompt and Linux shells. Windows PowerShell 5.1 drops the empty argument in `--weights ""`.

```bash
python train.py --data data/S5_L1.yaml --cfg cfg/yolov4-pacsp.cfg --weights "" --hyp data/hyp.scratch.yaml --epochs 500 --batch-size 16 --img-size 416 416 --device 0 --name S5_L1_IoU_seed42
```

| Loss selected in the code | Example of `--name` |
|---|---|
| IoU | `S5_L1_IoU_seed42` |
| NW-SOD | `S5_L1_NWD_seed42` |
| B-MOD | `S5_L1_BCD_seed42` |

For another composition, change `--data` and `--name`.

| Setting | Option | Notes |
|---|---|---|
| Image size | `--img-size TRAIN VAL` | Rounded up to a multiple of 64: 416 becomes 448 |
| Batch size | `--batch-size` | Gradients are accumulated to a nominal batch size of 64 |
| Epochs | `--epochs` | Default 300 |
| Initial weights | `--weights` | `""` starts from random initialization; a `.pt` checkpoint is loaded for fine-tuning |
| Hyperparameters | `--hyp` | Learning rate, loss weights, and augmentation |
| Optimizer | `--adam` | SGD by default |
| Data-loading workers | `--workers` | Default 8 |

**Hyperparameters.** `data/hyp.scratch.yaml` contains the values used by the command above. `data/hyp.scratch.s.yaml` differs in `cls`, `obj`, `translate`, and `scale`.

| Key | Value | Meaning |
|---|---:|---|
| `lr0`, `lrf` | 0.01, 0.1 | Initial learning rate; the final rate is `lr0 × lrf`, with cosine decay |
| `momentum`, `weight_decay` | 0.937, 0.0005 | SGD parameters |
| `warmup_epochs` | 3.0 | Warm-up length, at least 1,000 iterations |
| `box`, `cls`, `obj` | 0.05, 0.3, 0.6 | Loss weights; `cls` is multiplied by (number of classes) / 18 |
| `anchor_t` | 4.0 | Maximum width or height ratio between a label and an assigned anchor |
| `fl_gamma` | 0.0 | Focal loss disabled |
| `hsv_h`, `hsv_s`, `hsv_v` | 0.015, 0.7, 0.4 | Color augmentation |
| `translate`, `scale` | 0.1, 0.9 | Random translation; random scaling by a factor between 1 − 0.9 = 0.1 and 1 + 0.9 = 1.9 |
| `fliplr`, `mosaic`, `mixup` | 0.5, 1.0, 0.0 | Probabilities |

The loss constants are set in the code: `model.gr = 0.5` in `train.py`, `constant=12.8` in `wasserstein_loss()`, and `tau=0.5` in the BCD block, all three outside the hyperparameter file.

**Output.** Each run is written to `runs/train/<name>/`; a number is appended if the directory exists.

| File | Content |
|---|---|
| `opt.yaml`, `hyp.yaml` | Command-line options and hyperparameters |
| `results.txt` | One line per epoch, no header: epoch, GPU memory, training box / objectness / classification / total loss, number of targets, image size, precision, recall, mAP@0.5, mAP@0.5:0.95, validation box / objectness / classification loss |
| `results.png`, `precision-recall_curve.png` | Plots, written after training |
| `weights/best.pt` | Highest 0.1 · mAP@0.5 + 0.9 · mAP@0.5:0.95 on the validation split |
| `weights/last.pt` | Last epoch |

Validation during training uses a confidence threshold of 0.001 and an NMS threshold of 0.6, starts at the fourth epoch, and uses the validation split that also determines `best.pt`. `weights/` also receives checkpoints for other criteria, one every 25 epochs, and one per epoch from epoch 420 on, so a 500-epoch run needs tens of gigabytes of disk space.

**Resuming.** `--resume` clears the network path and stops with a missing `.cfg` file error. It also overwrites `opt.yaml` of the run. Resuming is therefore not possible with the supplied code.

## 8. Evaluation

```bash
python test.py --weights runs/train/S5_L1_BCD_seed42/weights/best.pt --data data/S5_L1.yaml --names data/S5_L1.names --cfg cfg/yolov4-pacsp.cfg --img-size 416 --batch-size 32 --conf-thres 0.001 --iou-thres 0.5 --task val --device 0 --verbose --name S5_L1_BCD_seed42
```

The command is the same for all losses. Use the `--data`, `--names`, and `--cfg` files that match the checkpoint.

| Option | Meaning | Default |
|---|---|---:|
| `--conf-thres` | Minimum confidence of detections entering NMS | 0.001 |
| `--iou-thres` | IoU threshold of NMS | 0.65 |
| `--img-size` | Image size, rounded up to a multiple of 64 | 640 |
| `--batch-size` | Batch size | 32 |
| `--verbose` | Report results per class | off |
| `--save-txt`, `--save-conf` | Save detections, and their confidence, as text files | off |

Pass both thresholds and the image size explicitly, and use the same values for all methods being compared. `--names` is required in practice, because its default file is not included.

**Metrics.** `test.py` prints precision, recall, mAP@0.5, and mAP@0.5:0.95, and saves the precision-recall curve to `runs/test/<name>/`.

- Detections are matched to labels of the same class by plain IoU (`box_iou()` in `utils/general.py`) at ten thresholds from 0.50 to 0.95. The matching does not depend on the training loss.
- NMS is applied per class with plain IoU and keeps at most 300 detections per image.
- Precision and recall are reported at a confidence of 0.1 and an IoU threshold of 0.5.
- AP is computed in `utils/metrics.py` by interpolating the precision envelope at 101 recall values. Beyond the highest recall reached by the detector, the last precision value is used instead of zero. AP therefore depends on `--conf-thres` and is not directly comparable with values from the COCO or DOTA evaluation tools.

Checkpoints are Python pickle files. Load them only from a trusted source.

## 9. Inference

```bash
python detect.py --weights runs/train/S5_L1_BCD_seed42/weights/best.pt --source data/samples --cfg cfg/yolov4-pacsp.cfg --names data/S5_L1.names --img-size 448 --conf-thres 0.5 --iou-thres 0.5 --device 0 --output inference/output
```

**The directory given by `--output` is deleted and created again at every start.** Do not point it at a directory that contains other files.

## 10. Supplementary Materials

Additional experimental records and supporting materials are available in the [Supplementary Materials and Experimental Records](https://drive.google.com/drive/folders/1-pM6ryZJhc0xn9ORflDX1zApAT4Sbsht) folder.

| Directory | Content |
|---|---|
| `1_original_table2` | Available experimental records and evaluation results associated with the original Table 2 |
| `2_revised_table2` | Available experimental records, training logs, checkpoints, and additional experimental results associated with the revised Table 2 |
| `3_dataset` | Dataset-related materials and checkpoint history |
| `4_source_code` | Source code and accompanying documentation |

These materials are provided for inspection, verification, and further analysis.

## 11. Acknowledgements

- YOLOv4 implementation: [WongKinYiu/PyTorch_YOLOv4](https://github.com/WongKinYiu/PyTorch_YOLOv4)
- Normalized Wasserstein distance: [A Normalized Gaussian Wasserstein Distance for Tiny Object Detection](https://arxiv.org/abs/2110.13389)
- DOTA dataset: [captain-whu.github.io/DOTA](https://captain-whu.github.io/DOTA/)
