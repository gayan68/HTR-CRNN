# HTR-CRNN

Supervised training and validation of a CRNN for line-level handwritten text recognition (HTR).

## Installation

The reference environment uses Python 3.11.8, PyTorch 2.6.0 and CUDA 12.4. Install the PyTorch wheel, then the project dependencies:

```bash
python -m pip install torch==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

## Data

The loaders are in `src/data/datasets/htr_dataset.py`. Choose one with `--dataset_type` (in both training and evaluation).

### Line images (`--dataset_type images`, default)

Each split folder has an `images/` folder with the line images (subfolders allowed; png, jpg, jpeg, tif, tiff or bmp) and a `gt_text/` folder with a same-name UTF-8 `.txt` ground-truth file per image. Images without a ground-truth file are skipped.

```text
DATASETS/
└── Bentham/
    └── text_lines_dataset1/
        ├── charset2.txt
        ├── train/
        │   ├── images/
        │   │   └── 0001.png
        │   └── gt_text/
        │       └── 0001.txt
        ├── val/
        └── test/
```

### LMDB (`--dataset_type lmdb`)

Each split folder holds an `lmdb/` database with encoded line images under `image-<id>` and UTF-8 transcriptions under matching `label-<id>` keys. The [LMDB Creator notebook](https://github.com/gayan68/ToolBox/blob/main/LMDB_Creator.ipynb) provides a conversion workflow.

```text
DATASETS/
└── Bentham/
    └── polygon_lines_dataset1/
        ├── charset2.txt
        ├── train/
        │   └── lmdb/
        ├── val/
        │   └── lmdb/
        └── test/
            └── lmdb/
```

### Charset

`charset2.txt` contains one character per line, including a newline after the final character. `data/charset2.txt` is provided as a reference alphabet.

## Training

Run from the repository root. The first positional argument is the output **directory**, where checkpoints such as `crnn_best.torch` are saved. Validation runs each epoch via `src/evaluate/supervised/eval_one_epoch_crnn.py`.

```bash
python -u src/train/supervised/train_crnn.py \
    "../../logs/CRNN/CRNN-042_run1" \
    --dataset_path "../../DATASETS/Bentham/text_lines_dataset1" \
    --dataset_type images \
    --charset "charset2.txt" \
    --batch_size 32 \
    --num_workers 4 \
    --nb_epochs_max 1500 \
    --lr_drop_patience 100 \
    --early_stop_patience 200 \
    --use_regularization 0 \
    --epoch_start_regularization 20000 \
    --height_max 160 \
    --width_max 1570 \
    --pad_left 64 \
    --pad_right 64 \
    --model_type "crnn"
```

## Evaluation

`src/evaluate/supervised/eval_crnn.py` evaluates a trained checkpoint on one split and prints the CER and WER of the main head. Use the same `--charset`, image size, padding and `--model_type` as for training.

```bash
python -u src/evaluate/supervised/eval_crnn.py \
    --path_model "../../logs/CRNN/CRNN-042_run1/crnn_best.torch" \
    --dataset_path "../../DATASETS/Bentham/text_lines_dataset1" \
    --dataset_type images \
    --charset "charset2.txt" \
    --split test \
    --batch_size 32 \
    --num_workers 4 \
    --height_max 160 \
    --width_max 1570 \
    --pad_left 64 \
    --pad_right 64 \
    --model_type "crnn" \
    --results_log "../../logs/CRNN/results.txt"
```

`--split` is the sub-folder of `--dataset_path` to evaluate (`test`, `val`, ...). `--results_log` is optional; when given, one line per run is appended with the checkpoint, data folder, CER and WER.

## Acknowledgement

The recognizer builds on [HTR best practices](https://github.com/georgeretsi/HTR-best-practices/).

```bibtex
@inproceedings{retsinas2022best,
  title={Best practices for a handwritten text recognition system},
  author={Retsinas, George and Sfikas, Giorgos and Gatos, Basilis and Nikou, Christophoros},
  booktitle={International Workshop on Document Analysis Systems},
  pages={247--259},
  year={2022},
  organization={Springer}
}
```

The optional center-loss regularization (`--use_regularization 1`) follows [Applying Center Loss to Neural Networks for Sequence Prediction](https://ieeexplore.ieee.org/abstract/document/11227321).

```bibtex
@inproceedings{corbille2025centerloss,
  title={Applying Center Loss to Neural Networks for Sequence Prediction: A Study for Handwriting Recognition},
  author={Corbill{\'e}, Simon and Barney Smith, Elisa H.},
  booktitle={2025 International Joint Conference on Neural Networks (IJCNN)},
  pages={1--7},
  year={2025},
  organization={IEEE},
  doi={10.1109/IJCNN64981.2025.11227321}
}
```
