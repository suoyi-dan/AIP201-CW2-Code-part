"""Manifest-driven data, matching the existing delete_11 ImageNet profile."""
import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms import InterpolationMode

PREPROCESS = {
    'profile': 'imagenet', 'size': 224, 'eval_resize': 256,
    'mean': [0.485, 0.456, 0.406], 'std': [0.229, 0.224, 0.225],
    'train_crop_scale': [0.5, 1.0], 'train_crop_ratio': [0.75, 4 / 3],
    'flip_probability': 0.5, 'train_interpolation': 'bicubic',
    'eval_interpolation': 'bilinear', 'antialias': True,
    'alpha_background': 'white', 'exif_transpose': True,
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def rgb_image(image):
    image = ImageOps.exif_transpose(image)
    if image.mode in ('RGBA', 'LA') or 'transparency' in image.info:
        image = image.convert('RGBA')
        background = Image.new('RGBA', image.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, image).convert('RGB')
    return image.convert('RGB')


def build_transform(training=False):
    geometry = [
        transforms.RandomResizedCrop(224, scale=(0.5, 1.0), ratio=(3 / 4, 4 / 3),
                                     interpolation=InterpolationMode.BICUBIC, antialias=True),
        transforms.RandomHorizontalFlip(0.5),
    ] if training else [
        transforms.Resize(256, interpolation=InterpolationMode.BILINEAR, antialias=True),
        transforms.CenterCrop(224),
    ]
    return transforms.Compose(geometry + [transforms.ToTensor(),
        transforms.Normalize(PREPROCESS['mean'], PREPROCESS['std'])])


def read_manifest(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def validate_data(root):
    root = Path(root)
    rows = read_manifest(root / 'manifest_clean.csv')
    subsets = {split: [r for r in rows if r['split'] == split]
               for split in ('train', 'val', 'test')}
    assert len(rows) == 7313
    assert {s: len(v) for s, v in subsets.items()} == {'train': 2914, 'val': 730, 'test': 3669}
    assert len({r['name'] for r in rows}) == len(rows)
    for split_rows in subsets.values():
        assert {int(r['label']) for r in split_rows} == set(range(37))
        for row in split_rows:
            path = (root / row['path']).resolve()
            assert path.is_relative_to(root.resolve()) and path.is_file()
    for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        for key in ('name', 'group_id', 'rgb_sha256', 'source_photo_group'):
            assert {r[key] for r in subsets[a]}.isdisjoint(r[key] for r in subsets[b])
    classes = json.loads((root / 'classes.json').read_text(encoding='utf-8'))
    assert [r['label'] for r in classes] == list(range(37))
    for row in rows:
        assert row['breed'] == classes[int(row['label'])]['breed']
    return {'counts': {s: len(v) for s, v in subsets.items()},
            'manifest_sha256': sha256(root / 'manifest_clean.csv'),
            'classes_sha256': sha256(root / 'classes.json')}


class OxfordPetDataset(Dataset):
    def __init__(self, root, split, augment=True):
        self.root = Path(root)
        self.samples = [r for r in read_manifest(self.root / 'manifest_clean.csv')
                        if r['split'] == split]
        if not self.samples:
            raise ValueError(f'Unknown or empty split: {split}')
        self.transform = build_transform(split == 'train' and augment)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        row = self.samples[index]
        with Image.open(self.root / row['path']) as image:
            image.load()
            tensor = self.transform(rgb_image(image))
        return tensor, int(row['label'])


def make_loader(root, split, batch_size=32, seed=42, augment=True):
    return DataLoader(OxfordPetDataset(root, split, augment), batch_size=batch_size,
                      shuffle=split == 'train', num_workers=0,
                      generator=torch.Generator().manual_seed(seed))


def preprocess_one(path):
    with Image.open(path) as image:
        image.load()
        return build_transform(False)(rgb_image(image)).unsqueeze(0)
