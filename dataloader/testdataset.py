import os
import glob
import torch
import random
import numpy as np
from PIL import Image
from functools import partial
from torch import nn
from torchvision import transforms
from torchvision.datasets.folder import IMG_EXTENSIONS
from torch.utils import data as data
import torch.nn.functional as F
from PIL import ImageFile
from transformers import AutoProcessor
ImageFile.LOAD_TRUNCATED_IMAGES = True
def exists(x):
    return x is not None

class TestDataset(data.Dataset):
    def __init__(self, 
                pngtxt_dir="/datasets_share_1/quyunpeng/trainset", 
                image_size=512,
                tokenizer=None,
                null_text_ratio=0.0,
                original_image_ratio = 0.0,
                center_crop=False,
                random_flip=True,
                resize_bak=True,
                convert_image_to="RGB",
                sr_scale=4,
        ):
        super(TestDataset, self).__init__()
        self.tokenizer = tokenizer
        self.resize_bak = resize_bak
        self.null_text_ratio = null_text_ratio
        self.original_image_ratio = original_image_ratio
        self.image_size = image_size
        self.sr_scale = sr_scale
        self.img_preproc = transforms.Compose([
            transforms.ToTensor(),
        ])
        self.img_paths = self._collect_image_paths(pngtxt_dir)

        print(f'[TestDataset] {pngtxt_dir}: {len(self.img_paths)} images')

        if len(self.img_paths) == 0:
            raise RuntimeError(f'No validation images found under {pngtxt_dir}')

    @staticmethod
    def _collect_image_paths(root):
        hr_dir = os.path.join(root, 'HR')
        if os.path.isdir(hr_dir):
            return sorted(
                p for p in glob.glob(os.path.join(hr_dir, '*'))
                if os.path.isfile(p) and p.lower().endswith(IMG_EXTENSIONS)
            )

        paths = [
            p for p in glob.glob(os.path.join(root, '**', '*'), recursive=True)
            if os.path.isfile(p)
            and p.lower().endswith(IMG_EXTENSIONS)
            and f'{os.sep}masks_png{os.sep}' not in p
        ]
        loveda_paths = [p for p in paths if f'{os.sep}images_png{os.sep}' in p]
        return sorted(loveda_paths or paths)


    def tokenize_caption(self, caption):            
        inputs = self.tokenizer(
            caption, max_length=self.tokenizer.model_max_length, padding="max_length", truncation=True, return_tensors="pt"
        )

        return inputs.input_ids

    def __getitem__(self, index):
        example = dict()

        # load image
        img_path = self.img_paths[index]
        GT_image = Image.open(img_path).convert('RGB')
        resolution = self.image_size
        GT_image_t = self.img_preproc(GT_image.resize((resolution, resolution)))
        example["pixel_values"] = GT_image_t.squeeze(0) * 2.0 - 1.0
        example['path'] = img_path

        lr_path = self.img_paths[index].replace("/HR/", "/LR/")
        if lr_path != self.img_paths[index] and os.path.exists(lr_path):
            LR_image = Image.open(lr_path).convert('RGB')
        else:
            lr_size = max(1, resolution // self.sr_scale)
            LR_image = GT_image.resize((resolution, resolution)).resize((lr_size, lr_size), Image.BICUBIC)

        if LR_image.size[-1] != resolution:
            LR_image = LR_image.resize((resolution, resolution), Image.BICUBIC)
        example["conditioning_pixel_values"] = self.img_preproc(LR_image).squeeze(0) * 2.0 - 1.0

        example["label_B"] = 0
    
        return example

    def __len__(self):
        return len(self.img_paths)
