import os
import pickle
import tarfile
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import BatchSampler, DataLoader, Dataset
from .utils import ensure_dir
CIFAR10_URL = 'https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz'
HF_CIFAR10_REPO = 'uoft-cs/cifar10'
CIFAR10_MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
CIFAR10_STD = np.array([0.247, 0.2435, 0.2616], dtype=np.float32)

class Compose:

    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image: np.ndarray) -> torch.Tensor:
        out = image
        for transform in self.transforms:
            out = transform(out)
        return out

class RandomHorizontalFlip:

    def __init__(self, p: float=0.5):
        self.p = float(p)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        pil = Image.fromarray(image)
        if np.random.rand() < self.p:
            pil = pil.transpose(Image.FLIP_LEFT_RIGHT)
        return np.array(pil)

class RandomCrop:

    def __init__(self, size: int, padding: int=0):
        self.size = int(size)
        self.padding = int(padding)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        pil = Image.fromarray(image)
        if self.padding > 0:
            pil = ImageOps.expand(pil, border=self.padding, fill=0)
        w, h = pil.size
        if w == self.size and h == self.size:
            return np.array(pil)
        left = np.random.randint(0, w - self.size + 1)
        top = np.random.randint(0, h - self.size + 1)
        return np.array(pil.crop((left, top, left + self.size, top + self.size)))

class ToTensorNormalize:

    def __init__(self, mean: np.ndarray, std: np.ndarray):
        self.mean = mean.reshape(1, 1, 3)
        self.std = std.reshape(1, 1, 3)

    def __call__(self, image: np.ndarray) -> torch.Tensor:
        arr = image.astype(np.float32) / 255.0
        arr = (arr - self.mean) / self.std
        arr = np.transpose(arr, (2, 0, 1))
        return torch.from_numpy(arr)

class BinaryPUTrainDataset(Dataset):

    def __init__(self, images: np.ndarray, labels: np.ndarray, labeled_positive_indices: np.ndarray, transform, unlabeled_indices: Optional[np.ndarray]=None):
        self.images = images
        self.labels = labels.astype(np.int64)
        self.transform = transform
        self.labeled_positive_indices = np.asarray(sorted(labeled_positive_indices.tolist()), dtype=np.int64)
        if unlabeled_indices is None:
            all_indices = np.arange(len(images), dtype=np.int64)
            mask = np.ones(len(images), dtype=bool)
            mask[self.labeled_positive_indices] = False
            self.unlabeled_indices = all_indices[mask]
        else:
            unlabeled_indices = np.asarray(unlabeled_indices, dtype=np.int64)
            lp = set(self.labeled_positive_indices.tolist())
            self.unlabeled_indices = np.asarray([int(i) for i in unlabeled_indices.tolist() if int(i) not in lp], dtype=np.int64)
        self.unlabeled_indices = np.asarray(sorted(set(self.unlabeled_indices.tolist())), dtype=np.int64)
        self._labeled_positive_set = set(self.labeled_positive_indices.tolist())
        self._unlabeled_set = set(self.unlabeled_indices.tolist())

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        image = self.transform(self.images[idx])
        is_pos = 1 if idx in self._labeled_positive_set else 0
        is_unl = 1 if idx in self._unlabeled_set else 0
        return (image, torch.tensor(is_pos, dtype=torch.float32), torch.tensor(is_unl, dtype=torch.float32), torch.tensor(self.labels[idx], dtype=torch.float32))

class BinaryEvalDataset(Dataset):

    def __init__(self, images: np.ndarray, labels: np.ndarray, transform):
        self.images = images
        self.labels = labels.astype(np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        image = self.transform(self.images[idx])
        return (image, torch.tensor(self.labels[idx], dtype=torch.float32))

class BalancedPUBatchSampler(BatchSampler):

    def __init__(self, labeled_positive_indices: Sequence[int], unlabeled_indices: Sequence[int], batch_size: int, pos_per_batch: int, steps_per_epoch: int, seed: int):
        self.labeled_positive_indices = np.asarray(list(labeled_positive_indices), dtype=np.int64)
        self.unlabeled_indices = np.asarray(list(unlabeled_indices), dtype=np.int64)
        self.batch_size = int(batch_size)
        self.pos_per_batch = max(1, min(int(pos_per_batch), self.batch_size - 1))
        self.unl_per_batch = self.batch_size - self.pos_per_batch
        self.steps_per_epoch = int(steps_per_epoch)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        rng = np.random.RandomState(self.seed + self.epoch)
        for _ in range(self.steps_per_epoch):
            pos = rng.choice(self.labeled_positive_indices, size=self.pos_per_batch, replace=len(self.labeled_positive_indices) < self.pos_per_batch)
            unl = rng.choice(self.unlabeled_indices, size=self.unl_per_batch, replace=len(self.unlabeled_indices) < self.unl_per_batch)
            batch = np.concatenate([pos, unl])
            rng.shuffle(batch)
            yield batch.tolist()

    def __len__(self) -> int:
        return self.steps_per_epoch

def _existing_local_dir(root: str, extracted_hint: str) -> Optional[str]:
    path = os.path.join(root, extracted_hint)
    if os.path.isdir(path):
        return path
    return None

def _existing_local_archive(root: str, url: str) -> Optional[str]:
    filename = url.split('/')[-1]
    path = os.path.join(root, filename)
    if os.path.isfile(path):
        return path
    return None

def _download_and_extract_local(url: str, root: str, extracted_hint: Optional[str]=None) -> str:
    ensure_dir(root)
    if extracted_hint is not None:
        hinted_dir = os.path.join(root, extracted_hint)
        if os.path.isdir(hinted_dir):
            return hinted_dir
    filename = url.split('/')[-1]
    archive_path = os.path.join(root, filename)
    if not os.path.exists(archive_path):
        raise FileNotFoundError(f'Missing dataset archive: {archive_path}\nPlace the archive there, extract the dataset under {root}, or switch to Hugging Face loading.')
    with tarfile.open(archive_path, 'r:gz') as tar:
        members = tar.getmembers()
        top_dirs = sorted({m.name.split('/')[0] for m in members if m.name})
        expected_root = extracted_hint or top_dirs[0]
        extracted_root = os.path.join(root, expected_root)
        if not os.path.exists(extracted_root):
            print(f'Extracting {archive_path} ...')
            tar.extractall(path=root)
    return extracted_root

def _load_cifar10_local(root: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    base_dir = _download_and_extract_local(CIFAR10_URL, root, extracted_hint='cifar-10-batches-py')
    train_images = []
    train_labels: List[int] = []
    for batch_id in range(1, 6):
        batch_path = os.path.join(base_dir, f'data_batch_{batch_id}')
        with open(batch_path, 'rb') as f:
            entry = pickle.load(f, encoding='latin1')
        data = entry['data'].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        train_images.append(data)
        train_labels.extend(entry['labels'])
    train_images_np = np.concatenate(train_images, axis=0)
    train_labels_np = np.asarray(train_labels, dtype=np.int64)
    test_path = os.path.join(base_dir, 'test_batch')
    with open(test_path, 'rb') as f:
        entry = pickle.load(f, encoding='latin1')
    test_images_np = entry['data'].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    test_labels_np = np.asarray(entry['labels'], dtype=np.int64)
    return (train_images_np, train_labels_np, test_images_np, test_labels_np)

def _require_hf_datasets():
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError('Hugging Face fallback requested, but the `datasets` package is not installed. Run `python3 -m pip install -r requirements.txt`.') from exc
    return load_dataset

def _detect_image_key(dataset) -> str:
    for key in ('img', 'image'):
        if key in dataset.features:
            return key
    for key in dataset.column_names:
        if key.lower() in ('img', 'image'):
            return key
    raise KeyError(f'Could not find an image column in dataset columns: {dataset.column_names}')

def _detect_label_key(dataset) -> str:
    for key in ('label', 'labels'):
        if key in dataset.features:
            return key
    for key in dataset.column_names:
        if key.lower() in ('label', 'labels'):
            return key
    raise KeyError(f'Could not find a label column in dataset columns: {dataset.column_names}')

def _decode_image_value(value) -> np.ndarray:
    if isinstance(value, np.ndarray):
        arr = value
    elif isinstance(value, Image.Image):
        arr = np.array(value.convert('RGB'))
    elif isinstance(value, dict):
        if 'bytes' in value and value['bytes'] is not None:
            from io import BytesIO
            arr = np.array(Image.open(BytesIO(value['bytes'])).convert('RGB'))
        elif 'path' in value and value['path']:
            arr = np.array(Image.open(value['path']).convert('RGB'))
        else:
            raise ValueError('Unsupported Hugging Face image dict format.')
    else:
        arr = np.array(value)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.shape[-1] != 3:
        raise ValueError(f'Expected RGB image with 3 channels, got shape {arr.shape}')
    return arr.astype(np.uint8)

def _hf_dataset_to_numpy(dataset) -> Tuple[np.ndarray, np.ndarray]:
    image_key = _detect_image_key(dataset)
    label_key = _detect_label_key(dataset)
    images: List[np.ndarray] = []
    labels: List[int] = []
    for example in dataset:
        images.append(_decode_image_value(example[image_key]))
        labels.append(int(example[label_key]))
    return (np.stack(images, axis=0), np.asarray(labels, dtype=np.int64))

def _load_cifar10_hf(root: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    load_dataset = _require_hf_datasets()
    cache_dir = ensure_dir(os.path.join(root, 'hf_cache'))
    print(f'Loading CIFAR-10 from Hugging Face repo `{HF_CIFAR10_REPO}` ...')
    train_ds = load_dataset(HF_CIFAR10_REPO, split='train', cache_dir=cache_dir)
    test_ds = load_dataset(HF_CIFAR10_REPO, split='test', cache_dir=cache_dir)
    tr_img, tr_cls = _hf_dataset_to_numpy(train_ds)
    te_img, te_cls = _hf_dataset_to_numpy(test_ds)
    return (tr_img, tr_cls, te_img, te_cls)

def _resolve_source(local_root: str, extracted_hint: str, url: str, source: str) -> str:
    source = str(source).lower()
    if source not in ('auto', 'local', 'huggingface', 'hf'):
        raise ValueError(f'Unsupported dataset source: {source}')
    if source == 'local':
        return 'local'
    if source in ('huggingface', 'hf'):
        return 'huggingface'
    if _existing_local_dir(local_root, extracted_hint) is not None:
        return 'local'
    if _existing_local_archive(local_root, url) is not None:
        return 'local'
    return 'huggingface'

def build_rgb_dataloaders(cfg: Dict, seed: int):
    dataset_name = cfg['name']
    root = ensure_dir(cfg.get('data_root', 'Data/RGB'))
    positive_classes = set(cfg['positive_classes'])
    batch_size = int(cfg.get('batch_size', 256))
    num_workers = int(cfg.get('num_workers', 0))
    labeled_positive_fraction = float(cfg.get('labeled_positive_fraction', 0.2))
    num_labeled_positive = cfg.get('num_labeled_positive', None)
    num_unlabeled_samples = cfg.get('num_unlabeled_samples', None)
    pos_fraction_in_batch = float(cfg.get('positive_fraction_in_batch', 0.25))
    steps_per_epoch = cfg.get('steps_per_epoch', None)
    source = cfg.get('source', 'auto')
    if dataset_name == 'CIFAR10':
        local_root = os.path.join(root, 'cifar10')
        resolved_source = _resolve_source(local_root, 'cifar-10-batches-py', CIFAR10_URL, source)
        if resolved_source == 'local':
            tr_img, tr_cls, te_img, te_cls = _load_cifar10_local(local_root)
        else:
            tr_img, tr_cls, te_img, te_cls = _load_cifar10_hf(local_root)
        mean, std, crop_size, padding = (CIFAR10_MEAN, CIFAR10_STD, 32, 4)
        extra_unlabeled = None
    else:
        raise ValueError(f'Unsupported RGB dataset: {dataset_name}')
    train_binary = np.isin(tr_cls, list(positive_classes)).astype(np.int64)
    test_binary = np.isin(te_cls, list(positive_classes)).astype(np.int64)
    positive_train_indices = np.where(train_binary == 1)[0]
    rs = np.random.RandomState(seed)
    rs.shuffle(positive_train_indices)
    if num_labeled_positive is not None:
        labeled_count = min(int(num_labeled_positive), len(positive_train_indices))
    else:
        labeled_count = max(1, int(round(labeled_positive_fraction * len(positive_train_indices))))
    labeled_positive_indices = np.sort(positive_train_indices[:labeled_count])
    if extra_unlabeled is not None:
        extra_labels = np.full(len(extra_unlabeled), -1, dtype=np.int64)
        tr_img = np.concatenate([tr_img, extra_unlabeled], axis=0)
        train_binary = np.concatenate([train_binary, extra_labels], axis=0)
    all_train_indices = np.arange(len(tr_img), dtype=np.int64)
    unlabeled_candidates = np.setdiff1d(all_train_indices, labeled_positive_indices, assume_unique=False)
    rs_unl = np.random.RandomState(seed + 1000003)
    rs_unl.shuffle(unlabeled_candidates)
    if num_unlabeled_samples is not None:
        requested_unl = int(num_unlabeled_samples)
        if requested_unl > len(unlabeled_candidates):
            raise ValueError(f'Requested num_unlabeled_samples={requested_unl}, but only {len(unlabeled_candidates)} unlabeled candidates are available for {dataset_name}. Reduce num_unlabeled_samples or verify the local CIFAR-10 files.')
        selected_unlabeled_indices = np.sort(unlabeled_candidates[:requested_unl])
    else:
        selected_unlabeled_indices = np.sort(unlabeled_candidates)
    train_transform = Compose([RandomCrop(crop_size, padding=padding), RandomHorizontalFlip(0.5), ToTensorNormalize(mean, std)])
    eval_transform = Compose([ToTensorNormalize(mean, std)])
    train_dataset = BinaryPUTrainDataset(tr_img, np.where(train_binary == -1, 0, train_binary), labeled_positive_indices, train_transform, unlabeled_indices=selected_unlabeled_indices)
    test_dataset = BinaryEvalDataset(te_img, test_binary, eval_transform)
    pos_per_batch = max(1, int(round(batch_size * pos_fraction_in_batch)))
    if steps_per_epoch is None:
        steps_per_epoch = max(1, int(np.ceil(len(train_dataset.unlabeled_indices) / float(max(1, batch_size - pos_per_batch)))))
    batch_sampler = BalancedPUBatchSampler(labeled_positive_indices=train_dataset.labeled_positive_indices, unlabeled_indices=train_dataset.unlabeled_indices, batch_size=batch_size, pos_per_batch=pos_per_batch, steps_per_epoch=int(steps_per_epoch), seed=seed)
    pin_memory = bool(torch.cuda.is_available())
    train_loader = DataLoader(train_dataset, batch_sampler=batch_sampler, num_workers=num_workers, pin_memory=pin_memory)
    test_loader = DataLoader(test_dataset, batch_size=max(256, batch_size), shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    info = {'dataset_name': dataset_name, 'num_train_images': int(len(tr_img)), 'num_test_images': int(len(te_img)), 'num_labeled_positive': int(len(train_dataset.labeled_positive_indices)), 'num_unlabeled': int(len(train_dataset.unlabeled_indices)), 'num_unlabeled_candidates': int(len(unlabeled_candidates)), 'requested_num_unlabeled': None if num_unlabeled_samples is None else int(num_unlabeled_samples), 'num_test_positive': int(test_binary.sum()), 'num_test_negative': int((1 - test_binary).sum()), 'positive_classes': sorted((int(v) for v in positive_classes)), 'labeled_positive_fraction': float(labeled_count / max(1, len(positive_train_indices))), 'data_source': resolved_source}
    return (train_loader, test_loader, batch_sampler, info)
