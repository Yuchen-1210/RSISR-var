import os
import glob
import torch
import random
import numpy as np
from PIL import Image
from functools import partial

from torch import nn
from torchvision import transforms
from torchvision.transforms import InterpolationMode, transforms
import torchvision.transforms.functional as TF
from torchvision.datasets.folder import DatasetFolder, IMG_EXTENSIONS
from torch.utils import data as data
from typing import Any, Callable, cast, Dict, List, Optional, Tuple, Union
from .realesrgan import RealESRGAN_degradation
from myutils.img_util import convert_image_to_fn
import pickle
from transformers import AutoProcessor
import torch.nn.functional as F
from test_varsr import pt_to_numpy, numpy_to_pil
import pandas as pd
import scipy.io
def exists(x):
    return x is not None


def has_file_allowed_extension(filename: str, extensions: Union[str, Tuple[str, ...]]) -> bool:
    """Checks if a file is an allowed extension.

    Args:
        filename (string): path to a file
        extensions (tuple of strings): extensions to consider (lowercase)

    Returns:
        bool: True if the filename ends with one of given extensions
    """
    return filename.lower().endswith(extensions if isinstance(extensions, str) else tuple(extensions))


if hasattr(Image, "Transpose"):
    _ROTATE_90 = Image.Transpose.ROTATE_90
    _ROTATE_180 = Image.Transpose.ROTATE_180
    _ROTATE_270 = Image.Transpose.ROTATE_270
else:
    _ROTATE_90 = Image.ROTATE_90
    _ROTATE_180 = Image.ROTATE_180
    _ROTATE_270 = Image.ROTATE_270


class RemoteSRAugment:
    def __init__(self, image_size, resize_scale=1.25, random_flip=True):
        self.image_size = int(image_size)
        self.resize_scale = max(1.0, float(resize_scale))
        self.random_flip = random_flip

    def __call__(self, image):
        resize_size = max(self.image_size, int(round(self.image_size * self.resize_scale)))
        image = TF.resize(image, [resize_size, resize_size], interpolation=InterpolationMode.LANCZOS)

        i, j, h, w = transforms.RandomCrop.get_params(
            image, output_size=(self.image_size, self.image_size)
        )
        image = TF.crop(image, i, j, h, w)

        if self.random_flip and random.random() < 0.5:
            image = TF.hflip(image)
        if self.random_flip and random.random() < 0.5:
            image = TF.vflip(image)

        rot_k = random.randint(0, 3)
        if rot_k == 1:
            image = image.transpose(_ROTATE_90)
        elif rot_k == 2:
            image = image.transpose(_ROTATE_180)
        elif rot_k == 3:
            image = image.transpose(_ROTATE_270)

        return image


class LocalImageDataset_LPM(data.Dataset):
    def __init__(self, 
                pngtxt_dir="trainset",
                neg_dir="trainset_neg",
                degradation_config_path=None,
                image_size=512,
                tokenizer=None,
                accelerator=None,
                control_type=None,
                null_text_ratio=0.0,
                center_crop=False,
                random_flip=True,
                resize_bak=True,
                convert_image_to="RGB",
        ):
        super(LocalImageDataset_LPM, self).__init__()
        self.tokenizer = tokenizer
        self.control_type = control_type
        self.resize_bak = resize_bak
        self.null_text_ratio = null_text_ratio

        self.degradation = RealESRGAN_degradation(degradation_config_path, device='cpu', geometric_augment=False)
        self.resize_scale = 1.25

        self.crop_preproc = RemoteSRAugment(image_size, resize_scale=self.resize_scale, random_flip=random_flip)
        self.neg_resize_preproc = RemoteSRAugment(image_size, resize_scale=self.resize_scale, random_flip=random_flip)
        self.img_preproc = transforms.Compose([
            transforms.ToTensor(),
        ])
        self.toPIL = transforms.ToPILImage()
        
        self.img_paths = self._collect_image_paths(pngtxt_dir)
        self.neg_paths = self._collect_image_paths(neg_dir) if neg_dir and os.path.isdir(neg_dir) else []


        self.labels = torch.zeros(len(self.img_paths))
        self.neg_labels = torch.ones(len(self.neg_paths))
        self.img_labels = torch.cat((self.labels, self.neg_labels), dim=0).tolist()
        self.img_paths.extend(self.neg_paths)
        print(f'[LocalImageDataset_LPM] train={len(self.labels)}, neg={len(self.neg_labels)}, total={len(self.img_paths)}')

        if len(self.img_paths) == 0:
            raise RuntimeError(f'No training images found under {pngtxt_dir}')

    @staticmethod
    def _collect_image_paths(root):
        if not root or not os.path.isdir(root):
            return []

        paths = [
            p for p in glob.glob(os.path.join(root, '**', '*'), recursive=True)
            if os.path.isfile(p)
            and has_file_allowed_extension(p, IMG_EXTENSIONS)
            and f'{os.sep}masks_png{os.sep}' not in p
        ]
        loveda_paths = [p for p in paths if f'{os.sep}images_png{os.sep}' in p]
        return sorted(loveda_paths or paths)


    def tokenize_caption(self, caption):
        if random.random() < self.null_text_ratio:
            caption = ""
            
        inputs = self.tokenizer(
            caption, max_length=self.tokenizer.model_max_length, padding="max_length", truncation=True, return_tensors="pt"
        )

        return inputs.input_ids

    def __getitem__(self, index):
        example = dict()

        # load image
        img_path = self.img_paths[index]
        label_B = self.img_labels[index]
        txt_path = img_path.replace(".png", ".txt")
        image = Image.open(img_path).convert('RGB')

        if label_B == 0:
            image = self.crop_preproc(image)
        elif label_B==1:
            image = self.neg_resize_preproc(image)
        GT_image_t, LR_image_t = self.degradation.degrade_process(np.asarray(image)/255., resize_bak=self.resize_bak)
        example["conditioning_pixel_values"] = LR_image_t.squeeze(0) * 2.0 - 1.0
        example["pixel_values"] = GT_image_t.squeeze(0) * 2.0 - 1.0
        example["label_B"] = int(label_B)
        example['img_path'] = img_path

        return example

    def __len__(self):
        return len(self.img_paths)
