import glob
import io
import os

import cv2
import lmdb
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.data.image.img_resize import image_resize, centered_img, random_position_img, top_left_img
from src.data.text.text_to_index import convert_text_to_index


IMG_EXTENSIONS = ("png", "jpg", "jpeg", "tif", "tiff", "bmp")


class _HTRLineDatasetBase(Dataset):
    """
    Shared preprocessing for line-level HTR datasets.
    Subclasses only have to provide __len__ and __getitem__, and call
    self._build_sample(img, line_id, label_str) with a grayscale numpy image.
    """

    def __init__(self,
                 fixed_size,
                 width_divisor,
                 padding_strategy,
                 pad_left,
                 pad_right,
                 char_dict,
                 transforms=None,
                 apply_blur: int = 0,
                 apply_noise: int = 0,
                 is_trainset=False,
                 invert_images=True):
        self.char_dict = char_dict
        self.fixed_size = fixed_size
        self.transforms = transforms
        self.padding_strategy = padding_strategy
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.width_divisor = width_divisor
        self.apply_blur = apply_blur
        self.apply_noise = apply_noise
        self.is_trainset = is_trainset
        self.invert_images = bool(invert_images)

    def _build_sample(self, img, line_id, label_str):
        labels_ind = convert_text_to_index(self.char_dict, label_str)

        img = np.array(img)

        # Binarize img
        if img.dtype == bool:
            img = img.astype(int)
            img *= 255
            print("Binarized img detected. Converted to uint8")

        if np.max(img) <= 1:
            img = (img * 255).astype(int)

        # Resize and pad
        img = img.astype(np.float32) / 255.0
        if self.invert_images:
            img = 1 - img
        img = np.clip(img, 0, 1)
        background_value = 0.0 if self.invert_images else 1.0

        fheight, fwidth = self.fixed_size[0], self.fixed_size[1]

        # https://github.com/georgeretsi/HTR-best-practices/blob/main/utils/transforms.py
        if self.is_trainset:
            nwidth = int(np.random.uniform(.75, 1.25) * img.shape[1])
            nheight = int((np.random.uniform(.9, 1.1) * img.shape[0] / img.shape[1]) * nwidth)
        else:
            nheight, nwidth = img.shape[0], img.shape[1]

        nheight, nwidth = max(4, min(fheight-16, nheight)), max(8, min(fwidth-32, nwidth))
        img = image_resize(img, height=int(1.0 * nheight), width=int(1.0 * nwidth))

        if self.padding_strategy == "top_left":
            img = top_left_img(img, (fheight, fwidth), border_value=background_value)
        elif self.padding_strategy == "random":
            img = random_position_img(img, (fheight, fwidth), border_value=background_value)
        else:
            img = centered_img(img, (fheight, fwidth), border_value=background_value)

        img = np.pad(img, ((0, 0), (self.pad_left, self.pad_right)), 'constant', constant_values=background_value)

        # Augmentation
        if self.transforms is not None:
            img = self.transforms(image=img)['image']

        imgs_shape = img.shape
        w_reduce = np.floor(imgs_shape[1] / self.width_divisor).astype(int)

        if self.apply_blur == 1:
            if np.random.rand() < .5:
                img = cv2.blur(img, (3, 3))

        img_tensor = torch.as_tensor(img, dtype=torch.float32)

        if self.apply_noise == 1:
            if np.random.rand() < .33:
                img_tensor += torch.rand(img_tensor.size())

        img_tensor = img_tensor.unsqueeze(0)  # Add channel dim

        sample = {
            "ids": line_id,

            "label_str": label_str,
            "label_ind": labels_ind,

            "img": img_tensor,
            "w_reduce": w_reduce
        }

        return sample


class HTRDatasetLMDB(_HTRLineDatasetBase):
    """
    Line dataset stored as LMDB in <dir_data>/lmdb, with keys image-<id> (encoded image)
    and label-<id> (UTF-8 transcription).
    """

    def __init__(self,
                 dir_data: str,
                 fixed_size,
                 width_divisor,
                 padding_strategy,
                 pad_left,
                 pad_right,
                 all_labels,
                 char_dict,
                 transforms: list = None,
                 apply_blur: int = 0,
                 apply_noise: int = 0,
                 is_trainset=False,
                 invert_images=True):
        super().__init__(fixed_size, width_divisor, padding_strategy, pad_left, pad_right, char_dict,
                         transforms, apply_blur, apply_noise, is_trainset, invert_images)
        self.keys = []

        self.lmdb_path = os.path.join(dir_data, "lmdb")
        self.env = None   # IMPORTANT: do NOT open LMDB here

        # Read keys ONLY using a temporary env
        tmp_env = lmdb.open(self.lmdb_path, readonly=True, lock=False)

        with tmp_env.begin() as txn:
            cursor = txn.cursor()  # create a cursor to iterate

            for key, value in cursor:
                key_str = key.decode()  # convert bytes -> string
                if key_str.startswith("image-"):
                    self.keys.append(key_str[6:])
        tmp_env.close()

    def __len__(self):
        """
        Returns the number of images in the dataset
        """
        return len(self.keys)

    def __getitem__(self, idx):
        if self.env is None:
            self.env = lmdb.open(self.lmdb_path, readonly=True, lock=False)

        with self.env.begin() as txn:
            img_key = f"image-{self.keys[idx]}".encode()
            gt_key = f"label-{self.keys[idx]}".encode()
            line_id = self.keys[idx]

            img_bin = txn.get(img_key)
            label_str = txn.get(gt_key).decode()  # string

        img = Image.open(io.BytesIO(img_bin)).convert("L")  # Convert to grayscale

        return self._build_sample(img, line_id, label_str)


class HTRDataset(_HTRLineDatasetBase):
    """
    Line dataset stored as image files, each with a ground-truth text file of the same name:

        <dir_data>/images/a01-000u-00.png
        <dir_data>/gt_text/a01-000u-00.txt

    Images are searched recursively in <dir_data>/images; a ground-truth file has the same
    relative path in <dir_data>/gt_text, with a .txt extension.
    If all_labels (dict: image id -> transcription) is given, it is used instead of the .txt files.
    Images without a transcription are skipped.
    """

    def __init__(self,
                 dir_data: str,
                 fixed_size,
                 width_divisor,
                 padding_strategy,
                 pad_left,
                 pad_right,
                 all_labels,
                 char_dict,
                 transforms: list = None,
                 apply_blur: int = 0,
                 apply_noise: int = 0,
                 is_trainset=False,
                 invert_images=True,
                 img_extensions=IMG_EXTENSIONS):
        super().__init__(fixed_size, width_divisor, padding_strategy, pad_left, pad_right, char_dict,
                         transforms, apply_blur, apply_noise, is_trainset, invert_images)

        self.image_paths = []
        self.labels_str = []
        self.id_item = []

        dir_images = os.path.join(dir_data, "images")
        dir_gt = os.path.join(dir_data, "gt_text")
        if not os.path.isdir(dir_images):
            raise FileNotFoundError(f"Image folder not found: {dir_images}")

        files_img = []
        for ext in img_extensions:
            files_img.extend(glob.glob(os.path.join(dir_images, "**", "*." + ext), recursive=True))
        files_img = sorted(set(files_img))

        nb_missing_label = 0
        for one_file in files_img:
            id_file = os.path.splitext(os.path.basename(one_file))[0]

            if all_labels is not None:
                if id_file not in all_labels:
                    nb_missing_label += 1
                    continue
                label_str = all_labels[id_file]
            else:
                rel_path = os.path.relpath(one_file, dir_images)
                path_label = os.path.join(dir_gt, os.path.splitext(rel_path)[0] + ".txt")
                if not os.path.isfile(path_label):
                    nb_missing_label += 1
                    continue
                with open(path_label, "r", encoding="utf-8-sig") as fp:
                    label_str = fp.read().rstrip("\r\n")

            self.labels_str.append(label_str)
            self.id_item.append(id_file)
            self.image_paths.append(one_file)

        if nb_missing_label > 0:
            print(f"{dir_data}: {nb_missing_label} image(s) skipped, no transcription found")

    def __len__(self):
        """
        Returns the number of images in the dataset
        """
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("L")  # Convert to grayscale

        return self._build_sample(img, self.id_item[idx], self.labels_str[idx])
