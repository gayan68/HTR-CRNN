"""
Evaluate a trained CRNN checkpoint on one split of a dataset and report CER / WER.

Example:
    python -u src/evaluate/supervised/eval_crnn.py \
        --path_model "../../logs/CRNN/CRNN-041_run1/crnn_best.torch" \
        --dataset_path "../../DATASETS/IAM/polygon_lines_dataset1" \
        --charset "charset2.txt" \
        --split test
"""
import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader

from src.data.collate.collate_batch import CollateImageLabelHTR
from src.data.datasets.htr_dataset import HTRDatasetLMDB, HTRDataset
from src.data.global_values.text_global_values import CTC_PAD, BLANK_STR_TOKEN
from src.data.text.charset_token import CharsetToken
from src.evaluate.supervised.eval_one_epoch_crnn import evaluate_one_epoch_crnn
from src.models.crnn import CRNN
from src.models.model_utils import load_pretrained_model


def get_args():
    parser = argparse.ArgumentParser(description="Evaluate a CRNN checkpoint (CER / WER).")

    parser.add_argument("--path_model", required=True, type=str, help="Checkpoint file, e.g. crnn_best.torch")
    parser.add_argument("--dataset_path", required=True, type=str)
    parser.add_argument("--dataset_type", default="images", type=str, choices=["lmdb", "images"],
                        help="lmdb: <split>/lmdb databases; images: line images with a same-name .txt ground-truth file")
    parser.add_argument("--charset", default="charset2.txt", type=str,
                        help="Charset file, relative to --dataset_path. Must be the one used for training.")
    parser.add_argument("--split", default="test", type=str, help="Sub-folder of --dataset_path to evaluate")

    parser.add_argument("--batch_size", default=32, type=int)
    parser.add_argument("--num_workers", default=4, type=int)
    parser.add_argument("--height_max", default=160, type=int)
    parser.add_argument("--width_max", default=1570, type=int)
    parser.add_argument("--pad_left", default=64, type=int)
    parser.add_argument("--pad_right", default=64, type=int)
    parser.add_argument("--model_type", default="crnn", type=str, choices=["crnn", "cnn"])

    parser.add_argument("--results_log", default="", type=str, help="Optional text file to append the results to")

    # Needed by load_pretrained_model; nothing is trained here
    parser.set_defaults(freeze_shortcut="No", freeze_encoder="No")

    return parser.parse_args()


def main():
    args = get_args()
    print(args)

    if not os.path.isfile(args.path_model):
        sys.exit(f"Checkpoint not found: {args.path_model}")

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"device: {device}")

    # Alphabet
    charset_path = os.path.join(args.dataset_path, args.charset)
    print(f"Charset path: {charset_path}")
    charset = CharsetToken([charset_path], use_blank=True)
    char_list = charset.get_charset_list()
    char_dict = charset.get_charset_dictionary()

    # Model (same configuration as train_crnn.py)
    cnn_cfg = [(2, 64), 'M', (4, 128), 'M', (4, 256)]
    head_cfg = (256, 3)  # (hidden dimension, num_layers blstm)
    width_divisor = 8

    model_reco = CRNN(cnn_cfg, head_cfg, charset.get_nb_char(), args.model_type)
    load_pretrained_model(args, model_reco, device, print_load_ok=False)
    model_reco = model_reco.to(device)

    # Data
    DatasetClass = HTRDatasetLMDB if args.dataset_type == "lmdb" else HTRDataset
    directory_split = os.path.join(args.dataset_path, args.split)
    eval_db = DatasetClass(directory_split,
                           (args.height_max, args.width_max),
                           width_divisor,
                           "center",
                           args.pad_left,
                           args.pad_right,
                           None,
                           char_dict)
    print(f"Nb samples {args.split}: {len(eval_db)}")

    collate_fn = CollateImageLabelHTR(imgs_pad_value=[0], pad_txt=CTC_PAD).collate_fn
    eval_dataloader = DataLoader(eval_db, num_workers=args.num_workers, batch_size=args.batch_size, pin_memory=(device.type == "cuda"),
                                 collate_fn=collate_fn, shuffle=False)

    ctc_loss_fn = torch.nn.CTCLoss(zero_infinity=True, reduction="mean")

    dict_result = evaluate_one_epoch_crnn(args,
                                          eval_dataloader,
                                          model_reco,
                                          device,
                                          char_list,
                                          char_dict[BLANK_STR_TOKEN],
                                          ctc_loss_fn)

    print("=" * 80)
    print(f"Checkpoint: {args.path_model}")
    print(f"Data: {directory_split}")
    dict_result["metrics_main"].print_cer_wer()

    if args.results_log:
        log_dir = os.path.dirname(args.results_log)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        with open(args.results_log, "a", encoding="utf-8") as fp:
            fp.write(f"{args.path_model}\t{directory_split}\t{dict_result['metrics_main'].str_cer_wer()}\n")
        print(f"Results appended to {args.results_log}")


if __name__ == "__main__":
    main()
