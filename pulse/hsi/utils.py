import logging
import os
import random
import time
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, roc_curve

def basic_logging(log_path=None) -> str:
    begin_time = time.strftime('%Y-%m-%d %H-%M-%S', time.localtime())
    log_path = os.path.join(log_path or './log', begin_time)
    os.makedirs(log_path, exist_ok=True)
    logging.basicConfig(filename=os.path.join(log_path, 'log.log'), filemode='w', format='%(asctime)s %(levelname)s %(message)s', level=logging.INFO, force=True)
    return log_path

def classmap2rgbmap(classmap: np.ndarray, palette, cls):
    palette = np.asarray(palette)
    h, w = classmap.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    if cls == 'mcc':
        index_map = classmap
    else:
        index_map = classmap * cls
    for i in range(h):
        for j in range(w):
            rgb[i, j, :] = palette[index_map[i, j], :]
    return Image.fromarray(rgb, mode='RGB')

class ScalarRecorder:

    def __init__(self):
        self.scalar = []

    def update_scalar(self, value):
        self.scalar.append(float(value))

    def get_mean(self):
        if not self.scalar:
            return 0.0
        return sum(self.scalar) / len(self.scalar)

def set_random_seed(seed: int):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def logits_norm(logits):
    normalized_1 = torch.sigmoid(logits)
    normalized_0 = torch.ones_like(normalized_1) - normalized_1
    normalized = torch.hstack([normalized_0, normalized_1])
    return normalized

def roc_auc(pred: np.ndarray, target: np.ndarray):
    auc = roc_auc_score(y_true=target, y_score=pred)
    fpr, tpr, threshold = roc_curve(y_true=target, y_score=pred)
    return (auc, fpr, tpr, threshold)

def pre_rec_f1(pred: np.ndarray, target: np.ndarray):
    pre = precision_score(target, pred, zero_division=0)
    rec = recall_score(target, pred, zero_division=0)
    f1 = f1_score(target, pred, zero_division=0)
    return (pre, rec, f1)

def all_metric(pred_pro: np.ndarray, pred_class: np.ndarray, target: np.ndarray):
    auc, fpr, tpr, threshold = roc_auc(pred_pro, target)
    pre, rec, f1 = pre_rec_f1(pred_class, target)
    return (auc, fpr, tpr, threshold, pre, rec, f1)
