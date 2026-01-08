from __future__ import print_function,division
import os
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import numbers
from collections.abc import Sequence
from typing import Tuple
from torch import Tensor
import torchvision.transforms.functional as F

def _setup_size(size, error_msg):
    if isinstance(size, numbers.Number):
        return int(size), int(size)
    if isinstance(size, Sequence) and len(size) == 1:
        return size[0], size[0]
    if len(size) != 2:
        raise ValueError(error_msg)
    return size

class My_RandomCrop(torch.nn.Module):
    @staticmethod
    def get_params(img: Tensor, output_size: Tuple[int, int]) -> Tuple[int, int, int, int]:
        w, h = F._get_image_size(img)
        th, tw = output_size
        if h + 1 < th or w + 1 < tw:
            raise ValueError(
                "Required crop size {} is larger then input image size {}".format((th, tw), (h, w))
            )
        if w == tw and h == th:
            return 0, 0, h, w
        i = torch.randint(0, h - th + 1, size=(1, )).item()
        j = torch.randint(0, w - tw + 1, size=(1, )).item()
        return i, j, th, tw

    def __init__(self, size, padding=None, pad_if_needed=False, fill=0, padding_mode="constant"):
        super().__init__()
        self.size = tuple(_setup_size(
            size, error_msg="Please provide only two dimensions (h, w) for size."
        ))
        self.padding = padding
        self.pad_if_needed = pad_if_needed
        self.fill = fill
        self.padding_mode = padding_mode

    def forward(self, img, crop_size=None):
        if self.padding is not None:
            img = F.pad(img, self.padding, self.fill, self.padding_mode)
        width, height = F._get_image_size(img)
        # pad the width if needed
        if self.pad_if_needed and width < self.size[1]:
            padding = [self.size[1] - width, 0]
            img = F.pad(img, padding, self.fill, self.padding_mode)
        # pad the height if needed
        if self.pad_if_needed and height < self.size[0]:
            padding = [0, self.size[0] - height]
            img = F.pad(img, padding, self.fill, self.padding_mode)
        if crop_size == None:
            i, j, h, w = self.get_params(img, self.size)
        else:
            i, j, h, w = crop_size
        return F.crop(img, i, j, h, w), (i, j, h, w)

    def __repr__(self):
        return self.__class__.__name__ + "(size={0}, padding={1})".format(self.size, self.padding)

class AlignedDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        super().__init__()
        classes, class_to_idx = self._find_classes(root_dir)
        self.domain_names = os.path.basename(root_dir)
        self.domain_nums = len(self.domain_names.split('-'))

        self.root_dir=root_dir
        self.transform=transform
        self.classes = classes
        self.class_to_idx = class_to_idx
        self.samples = self._make_dataset(self.root_dir, class_to_idx)
        if len(self.samples) == 0:
            msg = "Found 0 files in subfolders of: {}\n".format(self.root_dir)
            raise RuntimeError(msg)

    def change_transform(self):
        transforms_list = self.transform.transforms
        new_transforms_list = []
        for t in transforms_list:
            if not isinstance(t, transforms.RandomCrop):
                new_transforms_list.append(t)
            else:
                new_transforms_list.append(My_RandomCrop(t.size))
        return transforms.Compose(new_transforms_list)

    def __getitem__(self,index):
        img_path, target = self.samples[index]
        with Image.open(img_path) as img:
            image = img.convert('RGB')
            w, h = image.size
            w_crop = int(w / self.domain_nums)
            img_list = []
            for ind in range(self.domain_nums):
                img_list.append(image.crop((ind * w_crop, 0, (ind+1) * w_crop, h)))

        if self.transform is not None:
            new_transform = self.change_transform()
            for t in new_transform.transforms:
                if isinstance(t, My_RandomCrop):
                    img_list[0], size = t(img_list[0])
                    for ind in range(1, self.domain_nums):
                        img_list[ind] = t(img_list[ind], size)
                elif isinstance(t, transforms.ColorJitter):
                    t_ = t.get_params(t.brightness, t.contrast, t.saturation, t.hue)
                    for ind in range(self.domain_nums):
                        img_list[ind] = t_(img_list[ind])
                else:
                    for ind in range(self.domain_nums):
                        img_list[ind] = t(img_list[ind])
        return img_list, target
 
    def __len__(self):
        return len(self.samples)

    def _make_dataset(self, directory, class_to_idx):
        instances = []
        directory = os.path.expanduser(directory)
        for target_class in sorted(class_to_idx.keys()):
            class_index = class_to_idx[target_class]
            target_dir = os.path.join(directory, target_class)
            if not os.path.isdir(target_dir):
                continue
            for root, _, fnames in sorted(os.walk(target_dir, followlinks=True)):
                for fname in sorted(fnames):
                    path = os.path.join(root, fname)
                    item = path, class_index
                    instances.append(item)
        return instances

    def _find_classes(self, dir):
        classes = [d.name for d in os.scandir(dir) if d.is_dir()]
        classes.sort()
        class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}
        return classes, class_to_idx
