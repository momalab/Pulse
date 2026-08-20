from pathlib import Path
import numpy as np
import torch
from scipy.io import loadmat
from torch.utils import data
from torch.utils.data.dataloader import DataLoader
try:
    from osgeo import gdal
except Exception:
    gdal = None
try:
    import tifffile
except Exception:
    tifffile = None

def _np_mean_std_normalize(image, mean, std):
    if not isinstance(mean, np.ndarray):
        mean = np.array(mean, np.float32)
    if not isinstance(std, np.ndarray):
        std = np.array(std, np.float32)
    std = np.where(std < 1e-06, 1.0, std)
    shape = [1] * image.ndim
    shape[-1] = -1
    return (image - mean.reshape(shape)) / std.reshape(shape)

def _th_mean_std_normalize(image, mean, std):
    shape = [1] * image.dim()
    shape[-1] = -1
    mean = torch.tensor(mean, requires_grad=False).reshape(*shape)
    std = torch.tensor(std, requires_grad=False).reshape(*shape)
    std = torch.where(std < 1e-06, torch.ones_like(std), std)
    return image.sub(mean).div(std)

def mean_std_normalize(image, mean, std):
    print('Data normalization..........')
    if isinstance(image, np.ndarray):
        return _np_mean_std_normalize(image, mean, std)
    if isinstance(image, torch.Tensor):
        return _th_mean_std_normalize(image, mean, std)
    raise ValueError(f'The type {type(image)} is not supported')

def divisible_pad(image_list, size_divisor=128):
    max_shape = np.array([im.shape for im in image_list]).max(axis=0)
    max_shape[1] = int(np.ceil(max_shape[1] / size_divisor) * size_divisor)
    max_shape[2] = int(np.ceil(max_shape[2] / size_divisor) * size_divisor)
    out = np.zeros([len(image_list), max_shape[0], max_shape[1], max_shape[2]], np.float32)
    for i, resized_im in enumerate(image_list):
        out[i, :, 0:resized_im.shape[1], 0:resized_im.shape[2]] = torch.from_numpy(resized_im)
    return out

def get_train_test_label(cls, raw_label: np.ndarray, num_positive_train_samples, seed):
    rs = np.random.RandomState(seed)
    gt_mask_flatten = raw_label.ravel()
    train_label = raw_label.copy()
    test_label = raw_label.copy()
    positive_inds = np.where(gt_mask_flatten == cls)[0]
    rs.shuffle(positive_inds)
    positive_train_mask = np.zeros_like(gt_mask_flatten)
    positive_test_mask = np.ones_like(gt_mask_flatten)
    positive_train_mask[positive_inds[:num_positive_train_samples]] = 1
    positive_test_mask[positive_inds[:num_positive_train_samples]] = 0
    positive_train_mask = positive_train_mask.reshape(raw_label.shape)
    positive_test_mask = positive_test_mask.reshape(raw_label.shape)
    train_label = train_label * positive_train_mask
    test_label = test_label * positive_test_mask
    return (train_label, test_label)
try:
    from osgeo import gdal
except Exception:
    gdal = None
try:
    import tifffile
except Exception:
    tifffile = None

def _first_non_private_key(mat_dict):
    keys = [k for k in mat_dict.keys() if not k.startswith('__')]
    if not keys:
        raise KeyError('No non-private variables found in MAT file.')
    return keys[0]

def _ensure_hwc(data: np.ndarray) -> np.ndarray:
    data = np.asarray(data)
    if data.ndim == 3 and data.shape[0] < data.shape[1] and (data.shape[0] < data.shape[2]):
        data = np.transpose(data, (1, 2, 0))
    return data

def _resolve_path(filepath: str) -> str:
    p = Path(filepath)
    if p.exists():
        return str(p)
    candidates = []
    if p.suffix == '':
        candidates.extend([p.with_suffix('.tif'), p.with_suffix('.tiff'), p.with_suffix('.img'), p.with_suffix('.mat')])
        name = p.name
        if name.startswith('LKTrain'):
            candidates.append(p.with_name(name.replace('LKTrain', 'Train', 1)).with_suffix('.tif'))
        if name.startswith('LKTest'):
            candidates.append(p.with_name(name.replace('LKTest', 'Test', 1)).with_suffix('.tif'))
        if name == 'WHU-Hi-LongKou':
            candidates.append(p.with_suffix('.tif'))
            candidates.append(p.parent / 'WHU-Hi-LongKou.tif')
        if name == 'WHU-Hi-HanChuan':
            candidates.append(p.with_suffix('.tif'))
            candidates.append(p.parent / 'WHU-Hi-HanChuan.tif')
        if name == 'WHU-Hi-HongHu':
            candidates.append(p.with_suffix('.tif'))
            candidates.append(p.parent / 'WHU-Hi-HongHu.tif')
    for c in candidates:
        if c.exists():
            return str(c)
    return str(p)

def read_mat(filepath, key=None):
    filepath = _resolve_path(filepath)
    mat = loadmat(filepath)
    array_key = key or _first_non_private_key(mat)
    if array_key not in mat:
        raise KeyError(f'Key {array_key!r} not found in MAT file {filepath!r}. Available keys: {list(mat.keys())}')
    data = mat[array_key]
    if data.ndim == 3 and data.shape[0] < 8 and (data.shape[-1] > 8):
        data = np.transpose(data, (1, 2, 0))
    return data

def _read_tiff_without_gdal(filepath: str) -> np.ndarray:
    if tifffile is None:
        raise ModuleNotFoundError('Reading TIFF files without GDAL requires tifffile. Install it with: python -m pip install tifffile')
    return _ensure_hwc(tifffile.imread(filepath))

def read_envi(filepath):
    filepath = _resolve_path(filepath)
    suffix = Path(filepath).suffix.lower()
    if gdal is not None:
        dataset = gdal.Open(filepath, gdal.GA_ReadOnly)
        if dataset is not None:
            cols = dataset.RasterXSize
            rows = dataset.RasterYSize
            data = dataset.ReadAsArray(0, 0, cols, rows)
            return _ensure_hwc(data)
    if suffix in {'.tif', '.tiff'}:
        return _read_tiff_without_gdal(filepath)
    raise ModuleNotFoundError(f'GDAL/osgeo is required to read non-TIFF ENVI/UAV datasets, but it is not installed. File: {filepath!r}')
read_ENVI = read_envi

def read_hsi_file(filepath, key=None):
    filepath = _resolve_path(filepath)
    suffix = Path(filepath).suffix.lower()
    if suffix == '.mat':
        return read_mat(filepath, key=key)
    return read_envi(filepath)

def minibatch_sample(positive_train_indicator, unlabeled_train_indicator, sub_num_iter, seed):
    rs = np.random.RandomState(seed)
    positive_train_indicator_inds = np.where(positive_train_indicator.ravel() == 1)[0]
    positive_minibatch_size = int(len(positive_train_indicator_inds) / sub_num_iter)
    unlabeled_train_indicator_inds = np.where(unlabeled_train_indicator.ravel() == 1)[0]
    unlabeled_minibatch_size = int(len(unlabeled_train_indicator_inds) / sub_num_iter)
    rs.shuffle(positive_train_indicator_inds)
    rs.shuffle(unlabeled_train_indicator_inds)
    positive_train_inds_list = []
    unlabeled_train_inds_list = []
    cnt = 0
    while True:
        positive_train_inds = np.zeros_like(positive_train_indicator).ravel()
        unlabeled_train_inds = np.zeros_like(unlabeled_train_indicator).ravel()
        positive_left = cnt * positive_minibatch_size
        positive_right = min((cnt + 1) * positive_minibatch_size, len(positive_train_indicator_inds))
        if positive_left < positive_right:
            positive_fetch_inds = positive_train_indicator_inds[positive_left:positive_right]
            positive_train_inds[positive_fetch_inds] = 1
            positive_train_inds_list.append(positive_train_inds.reshape(positive_train_indicator.shape))
        unlabeled_left = cnt * unlabeled_minibatch_size
        unlabeled_right = min((cnt + 1) * unlabeled_minibatch_size, len(unlabeled_train_indicator_inds))
        if unlabeled_left < unlabeled_right:
            unlabeled_fetch_inds = unlabeled_train_indicator_inds[unlabeled_left:unlabeled_right]
            unlabeled_train_inds[unlabeled_fetch_inds] = 1
            unlabeled_train_inds_list.append(unlabeled_train_inds.reshape(unlabeled_train_indicator.shape))
        cnt += 1
        if positive_train_inds.sum() == 0 or unlabeled_train_inds.sum() == 0:
            dataset_length = min(len(positive_train_inds_list), len(unlabeled_train_inds_list))
            return (positive_train_inds_list[:dataset_length], unlabeled_train_inds_list[:dataset_length])
SEED = 2333

class MinibatchSampler(data.Sampler):

    def __init__(self, dataset):
        super().__init__()
        self.dataset = dataset
        self.g = torch.Generator()
        self.g.manual_seed(SEED)

    def __iter__(self):
        self.dataset.resample_minibatch()
        n = len(self.dataset)
        return iter(torch.randperm(n, generator=self.g).tolist())

    def __len__(self):
        return len(self.dataset)

class OccFullImageDataset(data.dataset.Dataset):

    def __init__(self, image, mask, cls, ratio, train_flag, np_seed, num_train_samples_per_class, sub_num_iter):
        self.image = image
        self.mask = mask
        self.cls = cls
        self.ratio = ratio
        self.train_flag = train_flag
        self.num_train_samples_per_class = num_train_samples_per_class
        self.sub_num_iter = sub_num_iter
        self._seed = np_seed
        self._rs = np.random.RandomState(np_seed)
        self.seeds_for_minibatchsample = [e for e in self._rs.randint(low=2147483648, size=9999)]
        self.preset()

    def preset(self):
        if self.train_flag:
            positive_train_indicator = self.get_positive_train_indicator()
            unlabeled_train_indicator = self.get_unlabeled_train_indicator()
            blob = divisible_pad([np.concatenate([self.image.transpose(2, 0, 1), self.mask[None, :, :], positive_train_indicator[None, :, :], unlabeled_train_indicator[None, :, :]], axis=0)], 16)
            self.im = blob[0, :self.image.shape[-1], :, :]
            self.positive_train_indicator = blob[0, -2, :, :]
            self.unlabeled_train_indicator = blob[0, -1, :, :]
            self.positive_inds_list, self.unlabeled_inds_list = minibatch_sample(self.positive_train_indicator, self.unlabeled_train_indicator, sub_num_iter=self.sub_num_iter, seed=self.seeds_for_minibatchsample.pop())
        else:
            positive_test_indicator, negative_test_indicator = self.get_test_indicator()
            blob = divisible_pad([np.concatenate([self.image.transpose(2, 0, 1), self.mask[None, :, :], positive_test_indicator[None, :, :], negative_test_indicator[None, :, :]], axis=0)], 16)
            self.im = blob[0, :self.image.shape[-1], :, :]
            self.positive_test_indicator = blob[0, -2, :, :]
            self.negative_test_indicator = blob[0, -1, :, :]

    def resample_minibatch(self):
        if self.train_flag:
            self.positive_inds_list, self.unlabeled_inds_list = minibatch_sample(self.positive_train_indicator, self.unlabeled_train_indicator, sub_num_iter=self.sub_num_iter, seed=self.seeds_for_minibatchsample.pop())

    def get_positive_train_indicator(self):
        gt_mask_flatten = self.mask.ravel()
        positive_train_indicator = np.zeros_like(gt_mask_flatten)
        positive_train_indicator[np.where(gt_mask_flatten == self.cls)[0]] = 1
        return positive_train_indicator.reshape(self.mask.shape)

    def get_unlabeled_train_indicator(self):
        rs = np.random.RandomState(self._seed)
        gt_mask_flatten = self.mask.ravel()
        unlabeled_train_indicator = np.zeros_like(gt_mask_flatten)
        unlabeled_train_indicator[:min(int(self.num_train_samples_per_class * self.ratio), gt_mask_flatten.shape[0])] = 1
        rs.shuffle(unlabeled_train_indicator)
        return unlabeled_train_indicator.reshape(self.mask.shape)

    def get_test_indicator(self):
        gt_mask_flatten = self.mask.ravel()
        positive_test_indicator = np.zeros_like(gt_mask_flatten)
        negative_test_indicator = np.zeros_like(gt_mask_flatten)
        positive_test_indicator[np.where(gt_mask_flatten == self.cls)[0]] = 1
        negative_inds_negative = np.where(gt_mask_flatten != self.cls)[0]
        negative_inds_background = np.where(gt_mask_flatten == 0)[0]
        negative_test_indicator[negative_inds_negative] = 1
        negative_test_indicator[negative_inds_background] = 0
        return (positive_test_indicator.reshape(self.mask.shape), negative_test_indicator.reshape(self.mask.shape))

    def __getitem__(self, idx):
        if self.train_flag:
            return (self.im, self.positive_inds_list[idx], self.unlabeled_inds_list[idx])
        return (self.im, self.positive_test_indicator, self.negative_test_indicator)

    def __len__(self):
        if self.train_flag:
            return len(self.positive_inds_list)
        return 1

class SelectedTaskMatDataset(OccFullImageDataset):

    def __init__(self, image_path, gt_path, train_flage, num_positive_train_samples, sub_minibatch, ccls, ratio, image_key=None, gt_key=None, split_seed=2333):
        image = read_hsi_file(image_path, key=image_key)
        mask = read_hsi_file(gt_path, key=gt_key)
        if image.ndim != 3:
            raise ValueError(f'Expected image cube HxWxC, got shape {image.shape}')
        if mask.ndim == 3:
            mask = np.squeeze(mask)
        if mask.ndim != 2:
            raise ValueError(f'Expected 2D ground-truth mask, got shape {mask.shape}')
        image = image.astype(np.float32)
        mask = mask.astype(np.int64)
        im_cmean = image.reshape((-1, image.shape[-1])).mean(axis=0)
        im_cstd = image.reshape((-1, image.shape[-1])).std(axis=0)
        image = mean_std_normalize(image, im_cmean, im_cstd)
        self.split_seed = int(split_seed)
        self.image_key = image_key
        self.gt_key = gt_key
        super().__init__(image=image, mask=mask, cls=ccls, ratio=ratio, train_flag=train_flage, np_seed=split_seed, num_train_samples_per_class=num_positive_train_samples, sub_num_iter=sub_minibatch)

    def _all_positive_indices(self):
        return np.where(self.mask.ravel() == self.cls)[0]

    def _sampled_positive_indices(self):
        rs = np.random.RandomState(self.split_seed)
        pos_inds = self._all_positive_indices().copy()
        rs.shuffle(pos_inds)
        count = min(int(self.num_train_samples_per_class), len(pos_inds))
        return np.sort(pos_inds[:count])

    def get_positive_train_indicator(self):
        positive_train_indicator = np.zeros_like(self.mask.ravel())
        positive_train_indicator[self._sampled_positive_indices()] = 1
        return positive_train_indicator.reshape(self.mask.shape)

    def get_unlabeled_train_indicator(self):
        rs = np.random.RandomState(self._seed)
        gt_mask_flatten = self.mask.ravel()
        unlabeled_train_indicator = np.zeros_like(gt_mask_flatten)
        positive_train_inds = self._sampled_positive_indices()
        eligible = np.ones_like(gt_mask_flatten, dtype=bool)
        eligible[positive_train_inds] = False
        eligible_inds = np.where(eligible)[0]
        num_unlabeled = min(int(self.num_train_samples_per_class * self.ratio), len(eligible_inds))
        chosen = rs.choice(eligible_inds, size=num_unlabeled, replace=False)
        unlabeled_train_indicator[chosen] = 1
        return unlabeled_train_indicator.reshape(self.mask.shape)

    def get_test_indicator(self):
        gt_mask_flatten = self.mask.ravel()
        positive_test_indicator = np.zeros_like(gt_mask_flatten)
        negative_test_indicator = np.zeros_like(gt_mask_flatten)
        positive_inds = np.where(gt_mask_flatten == self.cls)[0]
        positive_test_indicator[positive_inds] = 1
        positive_test_indicator[self._sampled_positive_indices()] = 0
        negative_inds_negative = np.where(gt_mask_flatten != self.cls)[0]
        negative_inds_background = np.where(gt_mask_flatten == 0)[0]
        negative_test_indicator[negative_inds_negative] = 1
        negative_test_indicator[negative_inds_background] = 0
        return (positive_test_indicator.reshape(self.mask.shape), negative_test_indicator.reshape(self.mask.shape))

class IndianPinesDataset(SelectedTaskMatDataset):

    def __init__(self, image_path, gt_path, train_flage, num_positive_train_samples, sub_minibatch, ccls, ratio, split_seed=2333, image_key='indian_pines_corrected', gt_key='indian_pines_gt'):
        super().__init__(image_path=image_path, gt_path=gt_path, train_flage=train_flage, num_positive_train_samples=num_positive_train_samples, sub_minibatch=sub_minibatch, ccls=ccls, ratio=ratio, image_key=image_key, gt_key=gt_key, split_seed=split_seed)

class PaviaUniversityDataset(SelectedTaskMatDataset):

    def __init__(self, image_path, gt_path, train_flage, num_positive_train_samples, sub_minibatch, ccls, ratio, split_seed=2333, image_key='paviaU', gt_key='paviaU_gt'):
        super().__init__(image_path=image_path, gt_path=gt_path, train_flage=train_flage, num_positive_train_samples=num_positive_train_samples, sub_minibatch=sub_minibatch, ccls=ccls, ratio=ratio, image_key=image_key, gt_key=gt_key, split_seed=split_seed)
DEFAULT_SPLIT_SEED = 2333

class HanChuanDataset(OccFullImageDataset):

    def __init__(self, image_path, gt_path, train_flage, num_positive_train_samples, sub_minibatch, ccls, ratio, split_seed=DEFAULT_SPLIT_SEED):
        self.im_path = image_path
        self.gt_path = gt_path
        image = read_ENVI(self.im_path)
        mask = read_ENVI(self.gt_path)
        self.train_flag = train_flage
        self.cls = ccls
        self.num_train_samples_per_class = num_positive_train_samples
        im_cmean = image.reshape((-1, image.shape[-1])).mean(axis=0)
        im_cstd = image.reshape((-1, image.shape[-1])).std(axis=0)
        image = mean_std_normalize(image, im_cmean, im_cstd)
        super(HanChuanDataset, self).__init__(image=image, mask=mask, cls=self.cls, ratio=ratio, train_flag=self.train_flag, np_seed=int(split_seed), num_train_samples_per_class=self.num_train_samples_per_class, sub_num_iter=sub_minibatch)
DEFAULT_SPLIT_SEED = 2333

def _resolve_honghu_paths(image_path, gt_path):
    img = Path(image_path)
    gt = Path(gt_path)
    if img.is_file() and gt.is_file():
        return (str(img), str(gt))
    roots = []
    for p in (img, gt):
        if p.is_dir():
            roots.append(p)
        elif p.parent.exists():
            roots.append(p.parent)
    root = roots[0] if roots else img.parent
    image_candidates = [root / 'data', root / 'WHU-Hi-HongHu.tif', root / 'WHU-Hi-HongHu.img', root / 'WHU-Hi-HongHu']
    gt_candidates = [root / 'gt', root / 'WHU-Hi-HongHu_gt.tif', root / 'WHU-Hi-HongHu_gt.img', root / 'WHU-Hi-HongHu_gt']
    resolved_img = next((str(c) for c in image_candidates if c.exists()), None)
    resolved_gt = next((str(c) for c in gt_candidates if c.exists()), None)
    if resolved_img is None or resolved_gt is None:
        raise FileNotFoundError(f'Unable to resolve HongHu image/gt paths. Expected either direct files, data/gt links, or WHU-Hi-HongHu.tif and WHU-Hi-HongHu_gt.tif inside the dataset folder. Got image_path={image_path!r}, gt_path={gt_path!r}.')
    return (resolved_img, resolved_gt)

class HongHuDataset(OccFullImageDataset):

    def __init__(self, image_path, gt_path, train_flage, num_positive_train_samples, sub_minibatch, ccls, ratio, split_seed=DEFAULT_SPLIT_SEED):
        self.im_path, self.gt_path = _resolve_honghu_paths(image_path, gt_path)
        image = read_ENVI(self.im_path)
        mask = read_ENVI(self.gt_path)
        self.train_flag = train_flage
        self.num_train_samples_per_class = num_positive_train_samples
        self.sub_minibatch = sub_minibatch
        self.cls = ccls
        self.ratio = ratio
        self.split_seed = int(split_seed)
        im_cmean = image.reshape((-1, image.shape[-1])).mean(axis=0)
        im_cstd = image.reshape((-1, image.shape[-1])).std(axis=0)
        image = mean_std_normalize(image, im_cmean, im_cstd)
        train_label, test_label = get_train_test_label(cls=self.cls, raw_label=mask, num_positive_train_samples=self.num_train_samples_per_class, seed=self.split_seed)
        if self.train_flag:
            mask = train_label
        else:
            mask = test_label
        super(HongHuDataset, self).__init__(image=image, mask=mask, cls=self.cls, ratio=self.ratio, train_flag=self.train_flag, np_seed=self.split_seed, num_train_samples_per_class=self.num_train_samples_per_class, sub_num_iter=self.sub_minibatch)
DEFAULT_SPLIT_SEED = 2333

class LongKouDataset(OccFullImageDataset):

    def __init__(self, image_path, gt_path, train_flage, num_positive_train_samples, sub_minibatch, ccls, ratio, split_seed=DEFAULT_SPLIT_SEED):
        self.im_path = image_path
        self.gt_path = gt_path
        image = read_ENVI(self.im_path)
        mask = read_ENVI(self.gt_path)
        self.train_flag = train_flage
        self.cls = ccls
        self.num_train_samples_per_class = num_positive_train_samples
        im_cmean = image.reshape((-1, image.shape[-1])).mean(axis=0)
        im_cstd = image.reshape((-1, image.shape[-1])).std(axis=0)
        image = mean_std_normalize(image, im_cmean, im_cstd)
        super(LongKouDataset, self).__init__(image=image, mask=mask, cls=self.cls, ratio=ratio, train_flag=self.train_flag, np_seed=int(split_seed), num_train_samples_per_class=self.num_train_samples_per_class, sub_num_iter=sub_minibatch)

class PULSEDataLoader(DataLoader):

    def __init__(self, dataset):
        self.dataset = dataset
        sampler = MinibatchSampler(self.dataset)
        super().__init__(dataset, batch_size=1, shuffle=False, sampler=sampler, batch_sampler=None, pin_memory=torch.cuda.is_available(), drop_last=False, timeout=0, worker_init_fn=None)
DATASET_TYPES = {'IndianPinesDataset': IndianPinesDataset, 'PaviaUniversityDataset': PaviaUniversityDataset, 'HanChuanDataset': HanChuanDataset, 'HongHuDataset': HongHuDataset, 'LongKouDataset': LongKouDataset}

def build_dataloader(cfg):
    dataset_type = cfg.get('type')
    if dataset_type not in DATASET_TYPES:
        raise KeyError(f'Unknown dataset type: {dataset_type}')
    return PULSEDataLoader(DATASET_TYPES[dataset_type](**cfg['params']))
