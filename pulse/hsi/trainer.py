from abc import ABC, abstractmethod
from collections import OrderedDict
import csv
import json
import logging
import math
import os
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from .data import build_dataloader
from .loss import build_loss_function
from .model import build_model
from .utils import ScalarRecorder, all_metric, basic_logging, classmap2rgbmap, logits_norm

def build_optimizer(cfg):
    if cfg.get('type') != 'SGD':
        raise KeyError(f"Unknown optimizer type: {cfg.get('type')}")
    return torch.optim.SGD(**cfg['params'])

def build_lr_scheduler(cfg):
    if cfg.get('type') != 'ExponentialLR':
        raise KeyError(f"Unknown scheduler type: {cfg.get('type')}")
    return torch.optim.lr_scheduler.ExponentialLR(**cfg['params'])

class ConfidenceMaskedSharpenedKLLoss(nn.Module):

    def __init__(self, confidence_threshold=0.8, low_confidence_weight=0.0, teacher_temperature=0.7, equal_weight=False):
        super().__init__()
        self.confidence_threshold = float(confidence_threshold)
        self.low_confidence_weight = float(low_confidence_weight)
        self.teacher_temperature = float(teacher_temperature)
        self.equal_weight = equal_weight

    def forward(self, pred_student, pred_teacher, positive_mask, unlabeled_mask):
        positive_mask = positive_mask.unsqueeze(dim=0).float()
        unlabeled_mask = unlabeled_mask.unsqueeze(dim=0).float()
        p_student = logits_norm(pred_student) + 1e-08
        p_teacher = logits_norm(pred_teacher.detach() / max(self.teacher_temperature, 1e-06)) + 1e-08
        loss_raw = (nn.KLDivLoss(reduction='none')(torch.log(p_student), p_teacher) + nn.KLDivLoss(reduction='none')(torch.log(p_teacher), p_student)).sum(axis=1, keepdim=True)
        teacher_pos_prob = p_teacher[:, 1:2, :, :]
        teacher_conf = torch.maximum(teacher_pos_prob, 1.0 - teacher_pos_prob)
        high_conf = (teacher_conf >= self.confidence_threshold).float()
        unlabeled_weight = unlabeled_mask * (high_conf + self.low_confidence_weight * (1.0 - high_conf))
        p_loss = loss_raw * positive_mask
        u_loss = loss_raw * unlabeled_weight
        if not self.equal_weight:
            denom = torch.clamp(positive_mask.sum() + unlabeled_weight.sum(), min=1.0)
            loss = (p_loss.sum() + u_loss.sum()) / denom
        else:
            p_denom = torch.clamp(positive_mask.sum(), min=1.0)
            u_denom = torch.clamp(unlabeled_weight.sum(), min=1.0)
            loss = p_loss.sum() / p_denom + u_loss.sum() / u_denom
        return loss

def build_consistency_loss(trainer_params):
    if trainer_params.get('consistency_type', 'masked_sharpened_kl') != 'masked_sharpened_kl':
        raise ValueError('Only masked_sharpened_kl is supported by the released PULSE configuration.')
    return ConfidenceMaskedSharpenedKLLoss(confidence_threshold=trainer_params.get('consistency_confidence_threshold', 0.8), low_confidence_weight=trainer_params.get('consistency_low_confidence_weight', 0.0), teacher_temperature=trainer_params.get('teacher_temperature', 0.7), equal_weight=trainer_params.get('consistency_equal_weight', False))

def update_ema_variables(model, ema_model, alpha, global_step):
    alpha = min(1 - 1 / (global_step + 1), alpha)
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data.mul_(alpha).add_(param.data, alpha=1 - alpha)

class BaseTrainer(ABC):

    def __init__(self, trainer, dataset, model, loss_function, optimizer, lr_scheduler, meta):
        self.cfg_trainer = trainer
        self.cfg_dataset = dataset
        self.cfg_model = model
        self.cfg_loss_function = loss_function
        self.cfg_optimizer = optimizer
        self.cfg_lr_scheduler = lr_scheduler
        self.meta = meta
        self._build_device()
        self._build_components()
        self._build_log()
        self._copy_config()

    def _build_scalar_recoder(self):
        return ScalarRecorder()

    def _build_device(self):
        if torch.cuda.is_available():
            self.device = torch.device('cuda')
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            self.device = torch.device('mps')
        else:
            self.device = torch.device('cpu')

    def _build_log(self):
        folder_name = os.path.join(os.path.abspath('.'), self.meta['save_path'], self.cfg_dataset['train']['type'], self.cfg_trainer['type'], self.cfg_loss_function['type'], self.cfg_model['type'], str(self.cfg_dataset['train']['params']['ccls']))
        self.save_path = basic_logging(folder_name)
        print('The save path is:', self.save_path)

    def _copy_config(self):
        optimizer = {**self.cfg_optimizer, 'params': {key: value for key, value in self.cfg_optimizer['params'].items() if key != 'params'}}
        scheduler = {**self.cfg_lr_scheduler, 'params': {key: value for key, value in self.cfg_lr_scheduler['params'].items() if key != 'optimizer'}}
        snapshot = {'trainer': self.cfg_trainer, 'dataset': self.cfg_dataset, 'model': self.cfg_model, 'loss_function': self.cfg_loss_function, 'optimizer': optimizer, 'lr_scheduler': scheduler, 'meta': self.meta}
        with open(os.path.join(self.save_path, 'config.json'), 'w') as stream:
            json.dump(snapshot, stream, indent=2)

    def clip_recoder_grad_norm(self, model, grad_l2_norm):
        clip_val = self.cfg_trainer['params'].get('clip_grad', None)
        if clip_val is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_val)
        grads = [p.grad.detach() for p in model.parameters() if p.grad is not None]
        if grads:
            total_norm = torch.norm(torch.stack([torch.norm(g, 2.0) for g in grads]), 2.0)
            grad_l2_norm.update_scalar(total_norm.item())
        else:
            grad_l2_norm.update_scalar(0.0)

    @abstractmethod
    def _build_components(self):
        pass

    @abstractmethod
    def run(self, validation=True):
        pass

class PULSETrainer(BaseTrainer):

    def __init__(self, trainer, dataset, model, loss_function, optimizer, lr_scheduler, meta):
        params = trainer['params']
        self.eval_threshold = float(params.get('eval_threshold', 0.5))
        self.epoch_history = []
        self.extra_scalar_names = ['p_bce', 'unl_mean', 'compact', 'cov_pen', 'cov_value', 'hn_excess', 'hard_weight_mean', 'pos_mean', 'qtail', 'neg_weight_mean', 'hqr_rank', 'neg_ref', 'weak_pos_mean', 'weak_pos_teacher_mean', 'neg_tail_prob_mean', 'adaptive_target', 'rank_weight_active', 'hn_weight_active', 'teacher_anchor_target', 'pu_score_proxy', 'slow_teacher_active', 'pu_switch_metric', 'pu_checkpoint_score', 'pu_checkpoint_adjusted_score', 'pu_checkpoint_eligible', 'sr_unl_scale', 'sr_precision_gate', 'sr_recall_relief_gate', 'sr_barrier_loss', 'sr_memory_anchor', 'cal_pos_anchor', 'cal_neg_anchor', 'cal_gap', 'cal_alpha', 'cal_threshold_logit', 'cal_threshold_mid', 'cal_threshold_recall', 'cal_threshold_precision', 'cal_pu_score', 'cal_anchor_eligible', 'cal_pos_memory_drop', 'proto_loss', 'proto_rank', 'proto_pos_pull', 'proto_neg_push', 'proto_hidden_pull', 'proto_reliable_weight_mean', 'proto_hidden_weight_mean', 'proto_pos_sim_mean', 'proto_neg_sim_mean', 'proto_active', 'precision_residual_loss', 'precision_residual_active', 'precision_residual_weight_mean', 'precision_residual_far_weight_mean', 'precision_residual_anchor_logit', 'precision_residual_top_logit', 'pair_proto_loss', 'pair_proto_active', 'pair_proto_weight_mean', 'pair_proto_sim_margin', 'pair_proto_logit_margin', 'pair_proto_pos_anchor_logit', 'pair_proto_neg_anchor_logit', 'boundary_loss', 'boundary_pos_pull', 'boundary_hidden_pull', 'boundary_neg_push', 'boundary_ambiguous_logit', 'boundary_ambiguous_weight_mean', 'boundary_neg_weight_mean', 'boundary_hidden_weight_mean', 'boundary_pos_sim_mean', 'boundary_ambig_sim_mean', 'boundary_active', 'boundary_pos_anchor_logit', 'boundary_ambig_top_logit', 'dualview_loss', 'dualview_active', 'dualview_pos_pull', 'dualview_hidden_pull', 'dualview_neg_rank', 'dualview_neg_push', 'dualview_boundary_logit', 'dualview_view_agreement', 'dualview_neg_weight_mean', 'dualview_boundary_weight_mean', 'dualview_hidden_weight_mean', 'dualview_pos_support_mean', 'dualview_unl_support_mean', 'dualview_view_disagreement_mean', 'dualview_pos_anchor_logit', 'dualview_boundary_top_logit', 'dualview_tail_gate_mean', 'dualview_relative_far_mean', 'dualview_allowed_logit', 'dualview_late_boost', 'dualview_recall_guard', 'dualview_recall_guard_raw', 'dualview_recall_logit_peak', 'dualview_recall_support_peak', 'dualview_hidden_protect_mean', 'dualview_recall_guard_loss']
        self.use_slow_teacher = bool(params.get('use_slow_teacher', False))
        self.use_slow_teacher_after_switch = bool(params.get('use_slow_teacher_after_switch', True))
        self.slow_ema_alpha = float(params.get('slow_ema_alpha', 0.999))
        self.pu_switch_enable = bool(params.get('pu_switch_enable', False))
        self.pu_switch_min_epoch = int(params.get('pu_switch_min_epoch', 0))
        self.pu_switch_patience = int(params.get('pu_switch_patience', 5))
        self.pu_switch_threshold = float(params.get('pu_switch_threshold', 0.03))
        self.pu_switch_neg_weight = float(params.get('pu_switch_neg_weight', 1.0))
        self.pu_switch_cons_weight = float(params.get('pu_switch_cons_weight', 0.1))
        self.pu_switch_gap_weight = float(params.get('pu_switch_gap_weight', 0.5))
        self.consolidation_active = False
        self.pending_consolidation_activate = False
        self.pu_switch_streak = 0
        self.prev_pu_switch_snapshot = None
        self.latest_pu_switch_metric = 0.0
        self.current_epoch_teacher_source = 'ema'
        self.current_epoch_teacher_model = None
        self.pu_select_enable = bool(params.get('pu_select_enable', True))
        self.pu_select_min_epoch = int(params.get('pu_select_min_epoch', 0))
        self.pu_select_strategy = str(params.get('pu_select_strategy', 'legacy'))
        self.pu_select_score_tolerance = float(params.get('pu_select_score_tolerance', 0.04))
        self.pu_select_cov_min = params.get('pu_select_cov_min', None)
        self.pu_select_anchor_buffer = float(params.get('pu_select_anchor_buffer', 0.04))
        self.pu_select_rank_min = float(params.get('pu_select_rank_min', 0.0))
        self.pu_select_switch_weight = float(params.get('pu_select_switch_weight', 0.0))
        self.pu_select_rank_weight = float(params.get('pu_select_rank_weight', 0.0))
        self.pu_select_cons_weight = float(params.get('pu_select_cons_weight', 0.0))
        self.pu_select_epoch_weight = float(params.get('pu_select_epoch_weight', 0.0))
        self.pu_score_neg_weight = float(params.get('pu_score_neg_weight', 1.0))
        self.pu_score_cons_weight = float(params.get('pu_score_cons_weight', 0.1))
        self.pu_score_gap_weight = float(params.get('pu_score_gap_weight', 0.5))
        self.latest_pu_checkpoint_score = float('-inf')
        self.latest_pu_checkpoint_adjusted_score = float('-inf')
        self.latest_pu_checkpoint_eligible = 0.0
        self.best_pu_checkpoint_raw_score = float('-inf')
        self.best_pu_selection = None
        self.best_pu_selection_anchor_adjusted_score = float('-inf')
        self.best_pu_fallback_selection = None
        self.best_pu_fallback_selection_anchor_adjusted_score = float('-inf')
        self.pu_select_adjusted_tolerance = float(params.get('pu_select_adjusted_tolerance', 0.0))
        self.pu_select_prefer_latest = bool(params.get('pu_select_prefer_latest', False))
        self.pu_select_fallback_enable = bool(params.get('pu_select_fallback_enable', False))
        fallback_cov_min = params.get('pu_select_fallback_cov_min', None)
        self.pu_select_fallback_cov_min = None if fallback_cov_min is None else float(fallback_cov_min)
        self.pu_select_fallback_score_tolerance = float(params.get('pu_select_fallback_score_tolerance', max(self.pu_select_score_tolerance, 0.06)))
        self.pu_select_fallback_rank_min = float(params.get('pu_select_fallback_rank_min', self.pu_select_rank_min))
        self.pu_select_fallback_adjusted_tolerance = float(params.get('pu_select_fallback_adjusted_tolerance', self.pu_select_adjusted_tolerance))
        self.pu_select_fallback_use_only_if_no_primary = bool(params.get('pu_select_fallback_use_only_if_no_primary', True))
        self.current_epoch_train_stats = None
        self.support_calibration_enable = bool(params.get('support_calibration_enable', False))
        self.support_calibration_pos_quantile = float(params.get('support_calibration_pos_quantile', 0.1))
        self.support_calibration_unl_quantile = float(params.get('support_calibration_unl_quantile', 0.2))
        self.support_calibration_ema = float(params.get('support_calibration_ema', 0.9))
        self.support_calibration_memory_decay = float(params.get('support_calibration_memory_decay', 0.995))
        self.support_calibration_min_gap = float(params.get('support_calibration_min_gap', 0.05))
        self.support_calibration_alpha_low = float(params.get('support_calibration_alpha_low', 0.35))
        self.support_calibration_alpha_mid = float(params.get('support_calibration_alpha_mid', 0.5))
        self.support_calibration_alpha_high = float(params.get('support_calibration_alpha_high', 0.62))
        self.support_calibration_neg_center = float(params.get('support_calibration_neg_center', 0.65))
        self.support_calibration_neg_scale = float(params.get('support_calibration_neg_scale', 0.08))
        self.support_calibration_max_samples = int(params.get('support_calibration_max_samples', 200000))
        self.cal_pu_select_min_epoch = int(params.get('cal_pu_select_min_epoch', 40))
        self.cal_pu_select_score_tolerance = float(params.get('cal_pu_select_score_tolerance', 0.0))
        self.cal_pu_select_prefer_latest = bool(params.get('cal_pu_select_prefer_latest', False))
        self.cal_pu_score_gap_weight = float(params.get('cal_pu_score_gap_weight', 1.0))
        self.cal_pu_score_pos_weight = float(params.get('cal_pu_score_pos_weight', 0.25))
        self.cal_pu_score_neg_weight = float(params.get('cal_pu_score_neg_weight', 0.35))
        self.cal_pu_score_cons_weight = float(params.get('cal_pu_score_cons_weight', 0.05))
        self.cal_pu_score_rank_weight = float(params.get('cal_pu_score_rank_weight', 0.05))
        self.mode_gate_enable = bool(params.get('mode_gate_enable', False))
        self.mode_gate_min_epoch = int(params.get('mode_gate_min_epoch', self.cal_pu_select_min_epoch))
        self.mode_gate_score_tolerance = float(params.get('mode_gate_score_tolerance', 0.0))
        self.mode_gate_prefer_latest = bool(params.get('mode_gate_prefer_latest', False))
        self.mode_gate_gap_weight = float(params.get('mode_gate_gap_weight', 0.15))
        self.mode_gate_balance_weight = float(params.get('mode_gate_balance_weight', 0.2))
        self.mode_gate_neg_weight = float(params.get('mode_gate_neg_weight', 0.55))
        self.mode_gate_rank_weight = float(params.get('mode_gate_rank_weight', 0.12))
        self.mode_gate_cons_weight = float(params.get('mode_gate_cons_weight', 0.05))
        self.mode_gate_raw_bonus = float(params.get('mode_gate_raw_bonus', 0.02))
        self.mode_gate_extreme_penalty = float(params.get('mode_gate_extreme_penalty', 0.04))
        allowed_modes = params.get('mode_gate_allowed_modes', ['raw', 'cal_adapt', 'cal_mid', 'cal_precision'])
        if isinstance(allowed_modes, str):
            allowed_modes = [m.strip() for m in allowed_modes.split(',') if m.strip()]
        self.mode_gate_allowed_modes = list(allowed_modes)
        self.mode_gate_raw_preserve_enable = bool(params.get('mode_gate_raw_preserve_enable', True))
        self.mode_gate_calibration_min_gain = float(params.get('mode_gate_calibration_min_gain', 0.04))
        self.mode_gate_calibration_min_gap = float(params.get('mode_gate_calibration_min_gap', self.support_calibration_min_gap))
        self.mode_gate_calibration_min_balance = float(params.get('mode_gate_calibration_min_balance', 0.0))
        self.mode_gate_policy = str(params.get('mode_gate_policy', 'score')).lower()
        self.mode_gate_raw_first_enable = bool(params.get('mode_gate_raw_first_enable', False))
        self.mode_gate_raw_first_min_gain = float(params.get('mode_gate_raw_first_min_gain', max(self.mode_gate_calibration_min_gain, 0.1)))
        self.mode_gate_nonregression_calibration_min_gain = float(params.get('mode_gate_nonregression_calibration_min_gain', self.mode_gate_raw_first_min_gain))
        self.mode_gate_nonregression_same_epoch_margin = float(params.get('mode_gate_nonregression_same_epoch_margin', 0.04))
        self.mode_gate_nonregression_min_gap = float(params.get('mode_gate_nonregression_min_gap', max(self.mode_gate_calibration_min_gap, 0.1)))
        self.mode_gate_nonregression_min_balance = float(params.get('mode_gate_nonregression_min_balance', max(self.mode_gate_calibration_min_balance, 0.01)))
        self.mode_gate_nonregression_low_threshold_floor = float(params.get('mode_gate_nonregression_low_threshold_floor', -0.45))
        self.mode_gate_nonregression_max_neg_tail_for_low_threshold = float(params.get('mode_gate_nonregression_max_neg_tail_for_low_threshold', 0.72))
        self.mode_gate_nonregression_max_precision_residual_weight = float(params.get('mode_gate_nonregression_max_precision_residual_weight', 0.18))
        self.mode_gate_nonregression_require_nonnegative_pu_score = bool(params.get('mode_gate_nonregression_require_nonnegative_pu_score', False))
        self.mode_gate_nonregression_min_memory_drop_for_cal = float(params.get('mode_gate_nonregression_min_memory_drop_for_cal', 0.3))
        self.mode_gate_strict_calibration_min_gain = float(params.get('mode_gate_strict_calibration_min_gain', max(self.mode_gate_nonregression_calibration_min_gain, 0.25)))
        self.mode_gate_strict_same_epoch_margin = float(params.get('mode_gate_strict_same_epoch_margin', max(self.mode_gate_nonregression_same_epoch_margin, 0.08)))
        self.mode_gate_strict_min_gap = float(params.get('mode_gate_strict_min_gap', max(self.mode_gate_nonregression_min_gap, 0.12)))
        self.mode_gate_strict_min_balance = float(params.get('mode_gate_strict_min_balance', max(self.mode_gate_nonregression_min_balance, 0.018)))
        self.mode_gate_strict_min_memory_drop_for_cal = float(params.get('mode_gate_strict_min_memory_drop_for_cal', 0.18))
        self.mode_gate_strict_min_cal_pu_score = float(params.get('mode_gate_strict_min_cal_pu_score', 0.0))
        self.mode_gate_strict_max_boundary_weight = float(params.get('mode_gate_strict_max_boundary_weight', 0.35))
        self.mode_gate_strict_max_dual_boundary_weight = float(params.get('mode_gate_strict_max_dual_boundary_weight', 0.35))
        self.mode_gate_strict_allow_cal_when_memory_drop = bool(params.get('mode_gate_strict_allow_cal_when_memory_drop', True))
        self._cal_pos_anchor_ema = None
        self._cal_neg_anchor_ema = None
        self._cal_pos_anchor_memory = None
        self.current_epoch_calibration = {}
        self.current_epoch_ablation_metrics = {}
        super().__init__(trainer=trainer, dataset=dataset, model=model, loss_function=loss_function, optimizer=optimizer, lr_scheduler=lr_scheduler, meta=meta)
        self.build_scalar_recoder()

    def _build_train_dataloader(self):
        return build_dataloader(self.cfg_dataset['train'])

    def _build_validation_dataloader(self):
        return build_dataloader(self.cfg_dataset['test'])

    def _build_model(self):
        return build_model(self.cfg_model)

    def _build_loss_function(self):
        return build_loss_function(self.cfg_loss_function)

    def _build_optimizer(self):
        self.cfg_optimizer['params'].update(params=self.model_s.parameters())
        return build_optimizer(self.cfg_optimizer)

    def _build_lr_scheduler(self):
        self.cfg_lr_scheduler['params'].update(optimizer=self.optimizer_s)
        return build_lr_scheduler(self.cfg_lr_scheduler)

    def _build_components(self):
        self.train_dataloader = self._build_train_dataloader()
        self.validation_dataloader = self._build_validation_dataloader()
        self.model_s = self._build_model().to(self.device)
        self.model_t = self._build_model().to(self.device)
        self.model_t.load_state_dict(self.model_s.state_dict())
        self.model_t_slow = None
        if self.use_slow_teacher:
            self.model_t_slow = self._build_model().to(self.device)
            self.model_t_slow.load_state_dict(self.model_s.state_dict())
        self.loss_function_s = self._build_loss_function()
        self.consistency_loss = build_consistency_loss(self.cfg_trainer['params'])
        self.optimizer_s = self._build_optimizer()
        self.lr_scheduler_s = self._build_lr_scheduler()

    def build_scalar_recoder(self):
        self.loss_recorder_core = self._build_scalar_recoder()
        self.loss_recorder_total = self._build_scalar_recoder()
        self.cons_recorder = self._build_scalar_recoder()
        self.grad_l2_norm_s = self._build_scalar_recoder()
        self.pre_recorder_s = self._build_scalar_recoder()
        self.rec_recorder_s = self._build_scalar_recoder()
        self.f1_recorder_s = self._build_scalar_recoder()
        self.pre_recorder_t = self._build_scalar_recoder()
        self.rec_recorder_t = self._build_scalar_recoder()
        self.f1_recorder_t = self._build_scalar_recoder()
        self.extra_recorders = {name: self._build_scalar_recoder() for name in self.extra_scalar_names}

    def _split_model_output(self, output):
        feat = None
        pred = output
        if isinstance(output, tuple):
            if len(output) != 2:
                raise ValueError(f'Expected model output tuple of length 2, got {len(output)}')
            pred, feat = output
        if isinstance(pred, dict):
            main = pred['main']
        else:
            main = pred
        return (pred, main, feat)

    def _extract_main_logit(self, output):
        if isinstance(output, dict):
            return output['main']
        return output

    def _current_ema_alpha(self, epoch):
        params = self.cfg_trainer['params']
        if not params.get('ema_schedule', False):
            return float(params['ema_model_alpha'])
        alpha_start = float(params.get('ema_alpha_start', 0.95))
        alpha_end = float(params.get('ema_alpha_end', params['ema_model_alpha']))
        warm_epochs = int(params.get('ema_alpha_warm_epochs', params['max_iters']))
        if warm_epochs <= 1:
            return alpha_end
        t = min(max(epoch, 0), warm_epochs - 1) / float(warm_epochs - 1)
        return alpha_start + (alpha_end - alpha_start) * t

    def _slow_teacher_active(self):
        return bool(self.use_slow_teacher and self.use_slow_teacher_after_switch and self.consolidation_active and (self.model_t_slow is not None))

    def _active_teacher_model(self):
        if self._slow_teacher_active():
            return self.model_t_slow
        return self.model_t

    def _active_teacher_source(self):
        return 'slow_ema' if self._slow_teacher_active() else 'ema'

    def _safe_sigmoid(self, x):
        x = float(x)
        if x >= 0:
            z = math.exp(-x)
            return 1.0 / (1.0 + z)
        z = math.exp(x)
        return z / (1.0 + z)

    def _mask_like_logits(self, mask, logits):
        if mask.dim() == 2:
            mask = mask.unsqueeze(0).unsqueeze(0)
        elif mask.dim() == 3:
            if logits.dim() == 4 and mask.shape[0] == logits.shape[0]:
                mask = mask.unsqueeze(1)
            else:
                mask = mask.unsqueeze(0)
        elif mask.dim() == 4:
            pass
        else:
            raise ValueError(f'Unexpected mask shape for calibration: {tuple(mask.shape)}')
        return mask.to(logits.device).float()

    def _subsample_flat_cpu(self, values):
        values = values.detach().reshape(-1).float().cpu()
        max_samples = int(max(0, self.support_calibration_max_samples))
        if max_samples > 0 and values.numel() > max_samples:
            step = int(math.ceil(values.numel() / float(max_samples)))
            values = values[::step][:max_samples]
        return values

    def _default_support_calibration_state(self):
        return {'cal_pos_anchor': 0.0, 'cal_neg_anchor': 0.0, 'cal_gap': 0.0, 'cal_alpha': self.support_calibration_alpha_mid, 'cal_threshold_logit': 0.0, 'cal_threshold_mid': 0.0, 'cal_threshold_recall': 0.0, 'cal_threshold_precision': 0.0, 'cal_pu_score': float('-inf'), 'cal_anchor_eligible': 0.0, 'cal_pos_memory_drop': 0.0}

    def _update_support_calibration_state(self, pos_logits_chunks, unl_logits_chunks, epoch_number):
        if not self.support_calibration_enable or not pos_logits_chunks or (not unl_logits_chunks):
            state = self._default_support_calibration_state()
            self.current_epoch_calibration = state
            return state
        try:
            pos_logits = torch.cat(pos_logits_chunks, dim=0)
            unl_logits = torch.cat(unl_logits_chunks, dim=0)
        except Exception:
            state = self._default_support_calibration_state()
            self.current_epoch_calibration = state
            return state
        if pos_logits.numel() == 0 or unl_logits.numel() == 0:
            state = self._default_support_calibration_state()
            self.current_epoch_calibration = state
            return state
        q_pos = min(max(float(self.support_calibration_pos_quantile), 1e-06), 1.0)
        q_unl = min(max(float(self.support_calibration_unl_quantile), 1e-06), 1.0)
        pos_anchor_raw = float(torch.quantile(pos_logits, q_pos).item())
        neg_anchor_raw = float(torch.quantile(unl_logits, q_unl).item())
        ema = min(max(float(self.support_calibration_ema), 0.0), 0.9999)
        if self._cal_pos_anchor_ema is None:
            self._cal_pos_anchor_ema = pos_anchor_raw
        else:
            self._cal_pos_anchor_ema = ema * self._cal_pos_anchor_ema + (1.0 - ema) * pos_anchor_raw
        if self._cal_neg_anchor_ema is None:
            self._cal_neg_anchor_ema = neg_anchor_raw
        else:
            self._cal_neg_anchor_ema = ema * self._cal_neg_anchor_ema + (1.0 - ema) * neg_anchor_raw
        if self._cal_pos_anchor_memory is None:
            self._cal_pos_anchor_memory = self._cal_pos_anchor_ema
        else:
            decay = min(max(float(self.support_calibration_memory_decay), 0.0), 0.99999)
            self._cal_pos_anchor_memory = max(decay * self._cal_pos_anchor_memory, self._cal_pos_anchor_ema)
        pos_anchor = float(self._cal_pos_anchor_ema)
        neg_anchor = float(self._cal_neg_anchor_ema)
        min_gap = max(float(self.support_calibration_min_gap), 1e-06)
        gap = max(pos_anchor - neg_anchor, min_gap)
        train_stats = self.current_epoch_train_stats or {}
        neg_tail = float(train_stats.get('neg_tail_prob_mean', 0.0))
        cons = float(train_stats.get('cons', 0.0))
        weak_teacher = float(train_stats.get('weak_pos_teacher_mean', train_stats.get('weak_pos_mean', 0.0)))
        rank_weight = float(train_stats.get('rank_weight_active', 0.0))
        alpha_low = min(max(float(self.support_calibration_alpha_low), 0.0), 1.0)
        alpha_high = min(max(float(self.support_calibration_alpha_high), 0.0), 1.0)
        if alpha_high < alpha_low:
            alpha_low, alpha_high = (alpha_high, alpha_low)
        neg_gate = self._safe_sigmoid((neg_tail - self.support_calibration_neg_center) / max(self.support_calibration_neg_scale, 1e-06))
        alpha = alpha_low + (alpha_high - alpha_low) * neg_gate
        alpha_mid = min(max(float(self.support_calibration_alpha_mid), 0.0), 1.0)
        threshold_adapt = neg_anchor + alpha * gap
        threshold_mid = neg_anchor + alpha_mid * gap
        threshold_recall = neg_anchor + alpha_low * gap
        threshold_precision = neg_anchor + alpha_high * gap
        memory_drop = 0.0 if self._cal_pos_anchor_memory is None else max(0.0, float(self._cal_pos_anchor_memory) - pos_anchor)
        cal_pu_score = self.cal_pu_score_gap_weight * min(gap, 12.0) + self.cal_pu_score_pos_weight * weak_teacher + self.cal_pu_score_rank_weight * rank_weight - self.cal_pu_score_neg_weight * neg_tail - self.cal_pu_score_cons_weight * cons - 0.1 * memory_drop
        eligible = 1.0 if int(epoch_number) >= int(self.cal_pu_select_min_epoch) and gap >= min_gap else 0.0
        state = {'cal_pos_anchor': pos_anchor, 'cal_neg_anchor': neg_anchor, 'cal_gap': gap, 'cal_alpha': alpha, 'cal_threshold_logit': threshold_adapt, 'cal_threshold_mid': threshold_mid, 'cal_threshold_recall': threshold_recall, 'cal_threshold_precision': threshold_precision, 'cal_pu_score': cal_pu_score, 'cal_anchor_eligible': eligible, 'cal_pos_memory_drop': memory_drop}
        self.current_epoch_calibration = state
        return state

    def _compute_neg_proxy(self, train_stats):
        neg_tail_prob = float(train_stats.get('neg_tail_prob_mean', 0.0))
        if neg_tail_prob > 0.0:
            return neg_tail_prob
        return self._safe_sigmoid(float(train_stats.get('neg_ref', 0.0)))

    def _compute_pu_checkpoint_score(self, train_stats):
        weak_teacher = float(train_stats.get('weak_pos_teacher_mean', train_stats.get('weak_pos_mean', 0.0)))
        weak_student = float(train_stats.get('weak_pos_mean', weak_teacher))
        neg_proxy = self._compute_neg_proxy(train_stats)
        cons = float(train_stats.get('cons', 0.0))
        gap = abs(weak_teacher - weak_student)
        score = weak_teacher - self.pu_score_neg_weight * neg_proxy - self.pu_score_cons_weight * cons - self.pu_score_gap_weight * gap
        if float(train_stats.get('consolidation_active', 0.0)) > 0.5:
            score += 0.01
        return score

    def _compute_pu_select_cov_threshold(self, train_stats):
        if self.pu_select_cov_min is not None:
            return float(self.pu_select_cov_min)
        anchor = float(train_stats.get('teacher_anchor_target', train_stats.get('adaptive_target', 0.0)))
        return anchor + self.pu_select_anchor_buffer

    def _compute_pu_select_fallback_cov_threshold(self, train_stats):
        if self.pu_select_fallback_cov_min is not None:
            return float(self.pu_select_fallback_cov_min)
        return max(0.0, self._compute_pu_select_cov_threshold(train_stats) - 0.002)

    def _compute_pu_checkpoint_adjusted_score(self, train_stats, raw_score=None, epoch=None):
        if raw_score is None:
            raw_score = self._compute_pu_checkpoint_score(train_stats)
        switch_metric = float(train_stats.get('pu_switch_metric', self.latest_pu_switch_metric))
        if not math.isfinite(switch_metric):
            switch_metric = 0.0
        rank_weight = float(train_stats.get('rank_weight_active', 0.0))
        cons = float(train_stats.get('cons', 0.0))
        adjusted = raw_score
        adjusted -= self.pu_select_switch_weight * switch_metric
        adjusted += self.pu_select_rank_weight * rank_weight
        adjusted -= self.pu_select_cons_weight * cons
        if epoch is not None and self.pu_select_epoch_weight > 0.0:
            max_iters = float(max(1, self.cfg_trainer['params']['max_iters']))
            adjusted -= self.pu_select_epoch_weight * (float(epoch) / max_iters)
        return adjusted

    def _is_pu_checkpoint_eligible(self, train_stats, raw_score, epoch, running_best_raw=None):
        if epoch <= self.pu_select_min_epoch:
            return False
        if self.pu_select_strategy == 'legacy':
            return True
        cov_value = float(train_stats.get('cov_value', train_stats.get('weak_pos_teacher_mean', 0.0)))
        cov_threshold = self._compute_pu_select_cov_threshold(train_stats)
        if cov_value < cov_threshold:
            return False
        rank_weight = float(train_stats.get('rank_weight_active', 0.0))
        if rank_weight < self.pu_select_rank_min:
            return False
        if running_best_raw is None:
            running_best_raw = max(self.best_pu_checkpoint_raw_score, raw_score)
        return raw_score >= float(running_best_raw) - self.pu_select_score_tolerance

    def _is_pu_checkpoint_fallback_eligible(self, train_stats, raw_score, epoch, running_best_raw=None):
        if epoch <= self.pu_select_min_epoch:
            return False
        if self.pu_select_strategy == 'legacy':
            return True
        cov_value = float(train_stats.get('cov_value', train_stats.get('weak_pos_teacher_mean', 0.0)))
        cov_threshold = self._compute_pu_select_fallback_cov_threshold(train_stats)
        if cov_value < cov_threshold:
            return False
        rank_weight = float(train_stats.get('rank_weight_active', 0.0))
        if rank_weight < self.pu_select_fallback_rank_min:
            return False
        if running_best_raw is None:
            running_best_raw = max(self.best_pu_checkpoint_raw_score, raw_score)
        return raw_score >= float(running_best_raw) - self.pu_select_fallback_score_tolerance

    def _effective_pu_selection(self):
        if self.best_pu_selection is not None:
            return self.best_pu_selection
        return self.best_pu_fallback_selection

    def _save_pu_selection_checkpoint(self, teacher_model, student_path, teacher_path, slow_teacher_path=None):
        torch.save(self.model_s.state_dict(), student_path)
        torch.save(teacher_model.state_dict(), teacher_path)
        if self.model_t_slow is not None and self.save_path_t_slow is not None and (slow_teacher_path is not None):
            torch.save(self.model_t_slow.state_dict(), slow_teacher_path)

    def _update_best_pu_selection(self, current_selection, anchor_adjusted_score, row, score, adjusted_score, cov_threshold, teacher_model, student_path, teacher_path, slow_teacher_path=None, adjusted_tolerance=0.0, selection_mode='primary'):
        epoch = int(row['epoch'])
        selected_epoch = -1 if current_selection is None else int(current_selection.get('epoch', -1))
        selected_raw = float('-inf') if current_selection is None else float(current_selection.get('pu_checkpoint_score', float('-inf')))
        selected_adjusted = float('-inf') if current_selection is None else float(current_selection.get('pu_checkpoint_adjusted_score', current_selection.get('pu_selection_score', float('-inf'))))
        should_update = False
        new_anchor = anchor_adjusted_score
        if current_selection is None:
            should_update = True
            new_anchor = adjusted_score
        elif adjusted_score > anchor_adjusted_score + 1e-12:
            should_update = True
            new_anchor = adjusted_score
        elif abs(adjusted_score - anchor_adjusted_score) <= 1e-12:
            if self.pu_select_prefer_latest:
                if epoch > selected_epoch or (epoch == selected_epoch and score > selected_raw + 1e-12):
                    should_update = True
            elif score > selected_raw + 1e-12:
                should_update = True
        elif adjusted_tolerance > 0.0 and adjusted_score >= anchor_adjusted_score - adjusted_tolerance - 1e-12:
            if self.pu_select_prefer_latest and epoch > selected_epoch:
                should_update = True
            elif epoch == selected_epoch and adjusted_score > selected_adjusted + 1e-12:
                should_update = True
        elif adjusted_score > selected_adjusted + 1e-12:
            should_update = True
        elif abs(adjusted_score - selected_adjusted) <= 1e-12 and score > selected_raw + 1e-12:
            should_update = True
        if not should_update:
            return (current_selection, anchor_adjusted_score)
        self._save_pu_selection_checkpoint(teacher_model, student_path=student_path, teacher_path=teacher_path, slow_teacher_path=slow_teacher_path)
        selection = dict(row)
        selection['pu_checkpoint_score'] = score
        selection['pu_checkpoint_adjusted_score'] = adjusted_score
        selection['pu_checkpoint_eligible'] = 1.0
        selection['pu_selection_score'] = adjusted_score
        selection['pu_select_cov_threshold'] = cov_threshold
        selection['teacher_source'] = self.current_epoch_teacher_source
        selection['checkpoint_student_path'] = student_path
        selection['checkpoint_teacher_path'] = teacher_path
        selection['pu_selection_mode'] = selection_mode
        selection['pu_selection_anchor_adjusted_score'] = new_anchor
        if slow_teacher_path is not None:
            selection['checkpoint_slow_teacher_path'] = slow_teacher_path
        return (selection, new_anchor)

    def _update_pu_switch_state(self, epoch, train_stats):
        weak_teacher = float(train_stats.get('weak_pos_teacher_mean', train_stats.get('weak_pos_mean', 0.0)))
        weak_student = float(train_stats.get('weak_pos_mean', weak_teacher))
        neg_proxy = self._compute_neg_proxy(train_stats)
        cons = float(train_stats.get('cons', 0.0))
        gap = abs(weak_teacher - weak_student)
        if self.prev_pu_switch_snapshot is None:
            switch_metric = float('inf')
        else:
            drift = abs(weak_teacher - self.prev_pu_switch_snapshot['weak_teacher'])
            drift += self.pu_switch_neg_weight * abs(neg_proxy - self.prev_pu_switch_snapshot['neg_proxy'])
            switch_metric = drift + self.pu_switch_cons_weight * cons + self.pu_switch_gap_weight * gap
        self.latest_pu_switch_metric = switch_metric if math.isfinite(switch_metric) else 0.0
        if self.pu_switch_enable and (not self.consolidation_active) and (self.prev_pu_switch_snapshot is not None):
            if epoch >= self.pu_switch_min_epoch and switch_metric < self.pu_switch_threshold:
                self.pu_switch_streak += 1
            else:
                self.pu_switch_streak = 0
            if self.pu_switch_streak >= self.pu_switch_patience:
                self.pending_consolidation_activate = True
        self.prev_pu_switch_snapshot = {'weak_teacher': weak_teacher, 'neg_proxy': neg_proxy}

    def _maybe_update_loss_state(self, epoch):
        if hasattr(self.loss_function_s, 'set_training_state'):
            self.loss_function_s.set_training_state(epoch=epoch, max_iters=self.cfg_trainer['params']['max_iters'], consolidation_active=self.consolidation_active)

    def _evaluate_model(self, model, threshold, path, epoch):
        save_rgb_path = os.path.join(path, 'classmap')
        os.makedirs(save_rgb_path, exist_ok=True)
        model.eval()
        with torch.no_grad():
            for im, positive_test_mask, negative_test_mask in self.validation_dataloader:
                im = im.to(self.device)
                positive_test_mask = positive_test_mask.squeeze()
                negative_test_mask = negative_test_mask.squeeze()
                pred_raw = model(im)
                pred_pro = torch.sigmoid(self._extract_main_logit(pred_raw)).squeeze().cpu()
                pred_class = torch.where(pred_pro > threshold, 1, 0)
                cls_fig = classmap2rgbmap(pred_class[:self.meta['image_size'][0], :self.meta['image_size'][1]].numpy(), palette=self.meta['palette'], cls=self.cfg_dataset['train']['params']['ccls'])
                cls_fig.save(os.path.join(save_rgb_path, str(epoch + 1) + '.png'))
                mask = (positive_test_mask + negative_test_mask).bool()
                target = torch.masked_select(positive_test_mask.view(-1), mask.view(-1)).numpy()
                pred_class_masked = torch.masked_select(pred_class.view(-1).cpu(), mask.view(-1)).numpy()
                pred_pro_masked = torch.masked_select(pred_pro.view(-1).cpu(), mask.view(-1)).numpy()
                auc, fpr, tpr, threshold_arr, pre, rec, f1 = all_metric(pred_pro_masked, pred_class_masked, target)
        return (auc, fpr, tpr, threshold_arr, pre, rec, f1)

    def _evaluate_model_multi_logit_thresholds(self, model, thresholds):
        results = {}
        if not thresholds:
            return results
        model.eval()
        with torch.no_grad():
            for im, positive_test_mask, negative_test_mask in self.validation_dataloader:
                im = im.to(self.device)
                positive_test_mask = positive_test_mask.squeeze()
                negative_test_mask = negative_test_mask.squeeze()
                pred_raw = model(im)
                pred_logit = self._extract_main_logit(pred_raw).squeeze().cpu()
                pred_pro = torch.sigmoid(pred_logit)
                mask = (positive_test_mask + negative_test_mask).bool()
                target = torch.masked_select(positive_test_mask.view(-1), mask.view(-1)).numpy()
                pred_pro_masked = torch.masked_select(pred_pro.view(-1).cpu(), mask.view(-1)).numpy()
                for name, logit_threshold in thresholds.items():
                    thr = float(logit_threshold)
                    pred_class = torch.where(pred_logit > thr, 1, 0)
                    pred_class_masked = torch.masked_select(pred_class.view(-1).cpu(), mask.view(-1)).numpy()
                    auc, fpr, tpr, threshold_arr, pre, rec, f1 = all_metric(pred_pro_masked, pred_class_masked, target)
                    results[name] = {'auc': float(auc), 'precision': float(pre), 'recall': float(rec), 'f1': float(f1), 'logit_threshold': thr}
        return results

    def _calibration_thresholds_for_epoch(self):
        if not self.support_calibration_enable:
            return {}
        state = self.current_epoch_calibration or {}
        return {'cal_adapt': float(state.get('cal_threshold_logit', 0.0)), 'cal_mid': float(state.get('cal_threshold_mid', 0.0)), 'cal_recall': float(state.get('cal_threshold_recall', 0.0)), 'cal_precision': float(state.get('cal_threshold_precision', 0.0))}

    def _select_cal_anchor_bank_row(self, history=None):
        if not self.support_calibration_enable:
            return None
        history = self.epoch_history if history is None else history
        candidates = []
        for row in history:
            if float(row.get('cal_anchor_eligible', 0.0)) <= 0.5:
                continue
            score = float(row.get('cal_pu_score', float('-inf')))
            if not math.isfinite(score):
                continue
            candidates.append(row)
        if not candidates:
            return None
        best_score = max((float(r.get('cal_pu_score', float('-inf'))) for r in candidates))
        tol = max(0.0, float(self.cal_pu_select_score_tolerance))
        near_best = [r for r in candidates if float(r.get('cal_pu_score', float('-inf'))) >= best_score - tol]
        if self.cal_pu_select_prefer_latest:
            return max(near_best, key=lambda r: (int(r.get('epoch', 0)), float(r.get('cal_gap', 0.0))))
        return max(near_best, key=lambda r: (float(r.get('cal_pu_score', float('-inf'))), float(r.get('cal_gap', 0.0)), -int(r.get('epoch', 0))))

    def _mode_metric_keys(self, mode):
        if mode == 'raw':
            return ('precision_t', 'recall_t', 'f1_t', 'eval_threshold')
        return (f'precision_t_{mode}', f'recall_t_{mode}', f'f1_t_{mode}', f'threshold_logit_{mode}')

    def _score_mode_gate_candidate(self, row, mode):
        if not self.mode_gate_enable:
            return None
        epoch = int(row.get('epoch', 0) or 0)
        if epoch < int(self.mode_gate_min_epoch):
            return None
        if mode not in self.mode_gate_allowed_modes:
            return None
        pre_key, rec_key, f1_key, thr_key = self._mode_metric_keys(mode)
        if mode != 'raw' and f1_key not in row:
            return None
        weak_teacher = float(row.get('weak_pos_teacher_mean', row.get('weak_pos_mean', 0.0)) or 0.0)
        weak_student = float(row.get('weak_pos_mean', weak_teacher) or weak_teacher)
        neg_tail = float(row.get('neg_tail_prob_mean', 0.0) or 0.0)
        rank_weight = float(row.get('rank_weight_active', 0.0) or 0.0)
        cons = float(row.get('cons', 0.0) or 0.0)
        proto_active = float(row.get('proto_active', 0.0) or 0.0)
        proto_rel = float(row.get('proto_reliable_weight_mean', 0.0) or 0.0)
        base = weak_teacher - self.mode_gate_neg_weight * neg_tail + self.mode_gate_rank_weight * rank_weight + 0.04 * proto_active + 0.03 * min(proto_rel, 1.0) - self.mode_gate_cons_weight * cons - 0.2 * abs(weak_teacher - weak_student)
        if mode == 'raw':
            score = base + self.mode_gate_raw_bonus
            threshold = 0.0
        else:
            if float(row.get('cal_anchor_eligible', 0.0) or 0.0) <= 0.5:
                return None
            pos_anchor = float(row.get('cal_pos_anchor', 0.0) or 0.0)
            neg_anchor = float(row.get('cal_neg_anchor', 0.0) or 0.0)
            threshold = float(row.get(thr_key, 0.0) or 0.0)
            gap = max(0.0, pos_anchor - neg_anchor)
            pos_margin = pos_anchor - threshold
            neg_margin = threshold - neg_anchor
            balance = min(pos_margin, neg_margin)
            if not math.isfinite(balance):
                return None
            if gap < self.mode_gate_calibration_min_gap:
                return None
            if balance < self.mode_gate_calibration_min_balance:
                return None
            alpha_ref = {'cal_recall': 0.35, 'cal_mid': 0.5, 'cal_adapt': float(row.get('cal_alpha', 0.5) or 0.5), 'cal_precision': 0.62}.get(mode, 0.5)
            score = base + self.mode_gate_gap_weight * min(gap, 12.0) + self.mode_gate_balance_weight * balance
            score -= self.mode_gate_extreme_penalty * abs(alpha_ref - 0.5)
            if mode == 'cal_recall':
                score -= 0.03
            elif mode == 'cal_precision':
                score -= 0.01
        if not math.isfinite(score):
            return None
        out = dict(row)
        out['mode_gate_mode'] = mode
        out['mode_gate_score'] = float(score)
        out['mode_gate_threshold_logit'] = float(threshold)
        out['mode_gate_selection_uses_test_labels'] = 0.0
        pre_key, rec_key, f1_key, thr_key = self._mode_metric_keys(mode)
        out['mode_gate_precision_t'] = row.get(pre_key)
        out['mode_gate_recall_t'] = row.get(rec_key)
        out['mode_gate_f1_t'] = row.get(f1_key)
        out['mode_gate_raw_preserved'] = 0.0
        return out

    def _candidate_score_float(self, cand):
        if cand is None:
            return float('-inf')
        try:
            return float(cand.get('mode_gate_score', float('-inf')))
        except Exception:
            return float('-inf')

    def _choose_mode_gate_candidates(self, items):
        if not items:
            return None
        best_score = max((self._candidate_score_float(c) for c in items))
        tol = max(0.0, float(self.mode_gate_score_tolerance))
        near_best = [c for c in items if self._candidate_score_float(c) >= best_score - tol]
        if self.mode_gate_prefer_latest:
            return max(near_best, key=lambda c: (int(c.get('epoch', 0)), self._candidate_score_float(c)))
        return max(near_best, key=lambda c: (self._candidate_score_float(c), int(c.get('epoch', 0))))

    def _raw_candidate_by_epoch(self, raw_candidates):
        return {int(c.get('epoch', 0)): c for c in raw_candidates}

    def _passes_calibration_nonregression(self, cal_cand, raw_by_epoch, best_raw):
        if cal_cand is None or best_raw is None:
            return False
        mode = cal_cand.get('mode_gate_mode')
        if mode == 'raw':
            return True
        epoch = int(cal_cand.get('epoch', 0) or 0)
        same_raw = raw_by_epoch.get(epoch)
        cal_score = self._candidate_score_float(cal_cand)
        best_raw_score = self._candidate_score_float(best_raw)
        same_raw_score = self._candidate_score_float(same_raw) if same_raw is not None else best_raw_score
        if cal_score < best_raw_score + max(0.0, self.mode_gate_nonregression_calibration_min_gain):
            return False
        if cal_score < same_raw_score + max(0.0, self.mode_gate_nonregression_same_epoch_margin):
            return False
        gap = float(cal_cand.get('cal_gap', 0.0) or 0.0)
        if gap < max(self.mode_gate_nonregression_min_gap, self.mode_gate_calibration_min_gap):
            return False
        threshold = float(cal_cand.get('mode_gate_threshold_logit', 0.0) or 0.0)
        pos_anchor = float(cal_cand.get('cal_pos_anchor', 0.0) or 0.0)
        neg_anchor = float(cal_cand.get('cal_neg_anchor', 0.0) or 0.0)
        balance = min(pos_anchor - threshold, threshold - neg_anchor)
        if balance < self.mode_gate_nonregression_min_balance:
            return False
        neg_tail = float(cal_cand.get('neg_tail_prob_mean', 0.0) or 0.0)
        memory_drop = float(cal_cand.get('cal_pos_memory_drop', 0.0) or 0.0)
        if threshold < self.mode_gate_nonregression_low_threshold_floor and neg_tail > self.mode_gate_nonregression_max_neg_tail_for_low_threshold and (memory_drop < self.mode_gate_nonregression_min_memory_drop_for_cal):
            return False
        prec_w = float(cal_cand.get('precision_residual_weight_mean', 0.0) or 0.0)
        pair_w = float(cal_cand.get('pair_proto_weight_mean', 0.0) or 0.0)
        if max(prec_w, pair_w) > self.mode_gate_nonregression_max_precision_residual_weight and mode not in ('cal_precision',):
            return False
        if self.mode_gate_nonregression_require_nonnegative_pu_score and float(cal_cand.get('cal_pu_score', 0.0) or 0.0) < 0.0:
            return False
        return True

    def _passes_strict_calibration_nonregression(self, cal_cand, raw_by_epoch, best_raw):
        if not self._passes_calibration_nonregression(cal_cand, raw_by_epoch, best_raw):
            return False
        mode = cal_cand.get('mode_gate_mode')
        if mode == 'raw':
            return True
        cal_score = self._candidate_score_float(cal_cand)
        best_raw_score = self._candidate_score_float(best_raw)
        epoch = int(cal_cand.get('epoch', 0) or 0)
        same_raw = raw_by_epoch.get(epoch)
        same_raw_score = self._candidate_score_float(same_raw) if same_raw is not None else best_raw_score
        if cal_score < best_raw_score + max(0.0, self.mode_gate_strict_calibration_min_gain):
            return False
        if cal_score < same_raw_score + max(0.0, self.mode_gate_strict_same_epoch_margin):
            return False
        gap = float(cal_cand.get('cal_gap', 0.0) or 0.0)
        if gap < self.mode_gate_strict_min_gap:
            return False
        threshold = float(cal_cand.get('mode_gate_threshold_logit', 0.0) or 0.0)
        pos_anchor = float(cal_cand.get('cal_pos_anchor', 0.0) or 0.0)
        neg_anchor = float(cal_cand.get('cal_neg_anchor', 0.0) or 0.0)
        balance = min(pos_anchor - threshold, threshold - neg_anchor)
        if balance < self.mode_gate_strict_min_balance:
            return False
        cal_pu = float(cal_cand.get('cal_pu_score', 0.0) or 0.0)
        if cal_pu < self.mode_gate_strict_min_cal_pu_score:
            return False
        memory_drop = float(cal_cand.get('cal_pos_memory_drop', 0.0) or 0.0)
        if self.mode_gate_strict_allow_cal_when_memory_drop and memory_drop >= self.mode_gate_strict_min_memory_drop_for_cal:
            return True
        if mode not in ('cal_precision',):
            return False
        boundary_w = float(cal_cand.get('boundary_ambiguous_weight_mean', 0.0) or 0.0)
        dual_w = float(cal_cand.get('dualview_boundary_weight_mean', cal_cand.get('dual_view_boundary_weight_mean', 0.0)) or 0.0)
        if boundary_w > self.mode_gate_strict_max_boundary_weight or dual_w > self.mode_gate_strict_max_dual_boundary_weight:
            return False
        return True

    def _select_pu_mode_gate_row(self, history=None):
        if not self.mode_gate_enable:
            return None
        history = self.epoch_history if history is None else history
        candidates = []
        modes = [m for m in self.mode_gate_allowed_modes if m in ['raw', 'cal_adapt', 'cal_mid', 'cal_recall', 'cal_precision']]
        if 'raw' not in modes:
            modes = ['raw'] + modes
        for row in history:
            for mode in modes:
                cand = self._score_mode_gate_candidate(row, mode)
                if cand is not None:
                    candidates.append(cand)
        if not candidates:
            return None
        if not self.mode_gate_raw_preserve_enable:
            return self._choose_mode_gate_candidates(candidates)
        raw_candidates = [c for c in candidates if c.get('mode_gate_mode') == 'raw']
        cal_candidates = [c for c in candidates if c.get('mode_gate_mode') != 'raw']
        best_raw = self._choose_mode_gate_candidates(raw_candidates)
        if best_raw is None:
            return self._choose_mode_gate_candidates(candidates)
        raw_score = self._candidate_score_float(best_raw)
        if self.mode_gate_policy == 'raw_first_strict':
            raw_by_epoch = self._raw_candidate_by_epoch(raw_candidates)
            eligible_cal = [c for c in cal_candidates if self._passes_strict_calibration_nonregression(c, raw_by_epoch, best_raw)]
        elif self.mode_gate_policy == 'raw_first_nonregression' or self.mode_gate_raw_first_enable:
            raw_by_epoch = self._raw_candidate_by_epoch(raw_candidates)
            eligible_cal = [c for c in cal_candidates if self._passes_calibration_nonregression(c, raw_by_epoch, best_raw)]
        else:
            min_gain = max(0.0, float(self.mode_gate_calibration_min_gain))
            eligible_cal = [c for c in cal_candidates if self._candidate_score_float(c) >= raw_score + min_gain]
        best_cal = self._choose_mode_gate_candidates(eligible_cal)
        if best_cal is None:
            out = dict(best_raw)
            out['mode_gate_raw_preserved'] = 1.0
            out['mode_gate_raw_fallback_score'] = raw_score
            out['mode_gate_policy'] = self.mode_gate_policy
            return out
        best_cal['mode_gate_raw_preserved'] = 0.0
        best_cal['mode_gate_raw_fallback_score'] = raw_score
        best_cal['mode_gate_policy'] = self.mode_gate_policy
        return best_cal

    def _train(self, epoch):
        totals = OrderedDict(((name, 0.0) for name in ['core', 'total', 'cons'] + self.extra_scalar_names))
        num_iter = 0
        self.model_s.train()
        teacher_model = self._active_teacher_model()
        self.current_epoch_teacher_model = teacher_model
        self.current_epoch_teacher_source = self._active_teacher_source()
        slow_teacher_flag = 1.0 if self._slow_teacher_active() else 0.0
        self._maybe_update_loss_state(epoch)
        cal_pos_logits_chunks = []
        cal_unl_logits_chunks = []
        for data, positive_train_mask, unlabeled_train_mask in self.train_dataloader:
            data = data.to(self.device)
            positive_train_mask = positive_train_mask.to(self.device)
            unlabeled_train_mask = unlabeled_train_mask.to(self.device)
            output_s = self.model_s(data, return_feat=True)
            target_s, main_s, feat_s = self._split_model_output(output_s)
            with torch.no_grad():
                output_t = teacher_model(data)
                target_t, main_t, _ = self._split_model_output(output_t)
                if self.support_calibration_enable:
                    pos_mask_cal = self._mask_like_logits(positive_train_mask, main_t) > 0.5
                    unl_mask_cal = self._mask_like_logits(unlabeled_train_mask, main_t) > 0.5
                    if int(pos_mask_cal.sum().item()) > 0:
                        cal_pos_logits_chunks.append(self._subsample_flat_cpu(main_t[pos_mask_cal]))
                    if int(unl_mask_cal.sum().item()) > 0:
                        cal_unl_logits_chunks.append(self._subsample_flat_cpu(main_t[unl_mask_cal]))
            stats = self.loss_function_s(target_s, target_t, positive_train_mask, unlabeled_train_mask, feat=feat_s)
            beta = float(self.cfg_trainer['params'].get('beta', 0.2))
            if epoch < int(self.cfg_trainer['params'].get('consistency_warmup', 0)):
                beta = 0.0
            cons = self.consistency_loss(main_s, main_t, positive_train_mask, unlabeled_train_mask)
            loss_total = stats['loss'] + beta * cons
            self.optimizer_s.zero_grad()
            loss_total.backward()
            self.clip_recoder_grad_norm(model=self.model_s, grad_l2_norm=self.grad_l2_norm_s)
            self.optimizer_s.step()
            update_ema_variables(self.model_s, self.model_t, alpha=self._current_ema_alpha(epoch), global_step=epoch)
            if self.model_t_slow is not None:
                update_ema_variables(self.model_t, self.model_t_slow, alpha=self.slow_ema_alpha, global_step=epoch)
            totals['core'] += float(stats['loss'].detach().cpu().item())
            totals['total'] += float(loss_total.detach().cpu().item())
            totals['cons'] += float(cons.detach().cpu().item())
            totals['slow_teacher_active'] += slow_teacher_flag
            for name in self.extra_scalar_names:
                if name == 'slow_teacher_active':
                    continue
                value = stats.get(name, None)
                if value is None:
                    continue
                totals[name] += float(value.detach().cpu().item())
            num_iter += 1
        self.lr_scheduler_s.step()
        epoch_stats = {name: totals[name] / max(num_iter, 1) for name in totals}
        self.current_epoch_train_stats = dict(epoch_stats)
        self.current_epoch_train_stats['cons'] = epoch_stats['cons']
        epoch_number = epoch + 1
        if self.support_calibration_enable:
            cal_state = self._update_support_calibration_state(cal_pos_logits_chunks, cal_unl_logits_chunks, epoch_number)
            epoch_stats.update(cal_state)
            self.current_epoch_train_stats.update(cal_state)
        else:
            self.current_epoch_calibration = self._default_support_calibration_state()
        self.latest_pu_checkpoint_score = self._compute_pu_checkpoint_score(self.current_epoch_train_stats)
        self._update_pu_switch_state(epoch, self.current_epoch_train_stats)
        self.current_epoch_train_stats['pu_switch_metric'] = self.latest_pu_switch_metric
        running_best_raw = max(self.best_pu_checkpoint_raw_score, self.latest_pu_checkpoint_score)
        self.latest_pu_checkpoint_adjusted_score = self._compute_pu_checkpoint_adjusted_score(self.current_epoch_train_stats, raw_score=self.latest_pu_checkpoint_score, epoch=epoch_number)
        self.latest_pu_checkpoint_eligible = 1.0 if self._is_pu_checkpoint_eligible(self.current_epoch_train_stats, raw_score=self.latest_pu_checkpoint_score, epoch=epoch_number, running_best_raw=running_best_raw) else 0.0
        manual_extras = {'slow_teacher_active': slow_teacher_flag, 'pu_switch_metric': self.latest_pu_switch_metric, 'pu_checkpoint_score': self.latest_pu_checkpoint_score, 'pu_checkpoint_adjusted_score': self.latest_pu_checkpoint_adjusted_score, 'pu_checkpoint_eligible': self.latest_pu_checkpoint_eligible}
        self.loss_recorder_core.update_scalar(epoch_stats['core'])
        self.loss_recorder_total.update_scalar(epoch_stats['total'])
        self.cons_recorder.update_scalar(epoch_stats['cons'])
        for name in self.extra_scalar_names:
            if name in manual_extras:
                self.extra_recorders[name].update_scalar(manual_extras[name])
            else:
                self.extra_recorders[name].update_scalar(epoch_stats.get(name, 0.0))

    def _validation(self, epoch):
        threshold = self.eval_threshold
        self.current_epoch_ablation_metrics = {}
        auc_s, fpr_s, tpr_s, threshold_s, pre_s, rec_s, f1_s = self._evaluate_model(self.model_s, threshold, self.save_path_s, epoch)
        teacher_model = self.current_epoch_teacher_model if self.current_epoch_teacher_model is not None else self._active_teacher_model()
        auc_t, fpr_t, tpr_t, threshold_t, pre_t, rec_t, f1_t = self._evaluate_model(teacher_model, threshold, self.save_path_t, epoch)
        self.pre_recorder_s.update_scalar(pre_s)
        self.rec_recorder_s.update_scalar(rec_s)
        self.f1_recorder_s.update_scalar(f1_s)
        self.pre_recorder_t.update_scalar(pre_t)
        self.rec_recorder_t.update_scalar(rec_t)
        self.f1_recorder_t.update_scalar(f1_t)
        if self.support_calibration_enable:
            thresholds = self._calibration_thresholds_for_epoch()
            cal_results = self._evaluate_model_multi_logit_thresholds(teacher_model, thresholds)
            for mode, result in cal_results.items():
                self.current_epoch_ablation_metrics[f'precision_t_{mode}'] = result['precision']
                self.current_epoch_ablation_metrics[f'recall_t_{mode}'] = result['recall']
                self.current_epoch_ablation_metrics[f'f1_t_{mode}'] = result['f1']
                self.current_epoch_ablation_metrics[f'threshold_logit_{mode}'] = result['logit_threshold']
        if epoch == self.cfg_trainer['params']['max_iters'] - 1:
            np.save(os.path.join(self.save_path_s, 'auc_roc_s.npy'), dict(fpr=fpr_s, tpr=tpr_s, threshold=threshold_s, auc=auc_s))
            np.save(os.path.join(self.save_path_t, 'auc_roc_t.npy'), dict(fpr=fpr_t, tpr=tpr_t, threshold=threshold_t, auc=auc_t))

    def _record_epoch_metrics(self, epoch):
        row = {'epoch': epoch + 1, 'loss_total': float(self.loss_recorder_total.scalar[-1]), 'loss_core': float(self.loss_recorder_core.scalar[-1]), 'cons': float(self.cons_recorder.scalar[-1]), 'eval_threshold': float(self.eval_threshold), 'teacher_source': self.current_epoch_teacher_source, 'precision_s': float(self.pre_recorder_s.scalar[-1]), 'recall_s': float(self.rec_recorder_s.scalar[-1]), 'f1_s': float(self.f1_recorder_s.scalar[-1]), 'precision_t': float(self.pre_recorder_t.scalar[-1]), 'recall_t': float(self.rec_recorder_t.scalar[-1]), 'f1_t': float(self.f1_recorder_t.scalar[-1])}
        for name in self.extra_scalar_names:
            row[name] = float(self.extra_recorders[name].scalar[-1])
        for name, value in (self.current_epoch_ablation_metrics or {}).items():
            row[name] = float(value)
        self.epoch_history.append(row)

    def _dump_epoch_metrics(self):
        if not self.epoch_history:
            return
        json_path = os.path.join(self.save_path, 'epoch_metrics.json')
        csv_path = os.path.join(self.save_path, 'epoch_metrics.csv')
        with open(json_path, 'w') as f:
            json.dump(self.epoch_history, f, indent=2)
        fieldnames = list(self.epoch_history[0].keys())
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.epoch_history)
        ablation_modes = ['cal_adapt', 'cal_mid', 'cal_recall', 'cal_precision']
        ablation_long_path = os.path.join(self.save_path, 'epoch_ablation_metrics.csv')
        with open(ablation_long_path, 'w', newline='') as f:
            fieldnames_long = ['epoch', 'mode', 'precision_t', 'recall_t', 'f1_t', 'threshold_logit', 'cal_pos_anchor', 'cal_neg_anchor', 'cal_gap', 'cal_alpha', 'cal_pu_score', 'cal_anchor_eligible', 'cal_pos_memory_drop', 'pu_checkpoint_score', 'pu_checkpoint_adjusted_score', 'neg_tail_prob_mean', 'rank_weight_active', 'sr_unl_scale', 'sr_precision_gate', 'sr_recall_relief_gate', 'proto_loss', 'proto_rank', 'proto_neg_push', 'proto_hidden_pull', 'proto_reliable_weight_mean', 'proto_hidden_weight_mean', 'proto_active', 'precision_residual_loss', 'precision_residual_active', 'precision_residual_weight_mean', 'precision_residual_far_weight_mean', 'precision_residual_anchor_logit', 'precision_residual_top_logit', 'pair_proto_loss', 'pair_proto_active', 'pair_proto_weight_mean', 'pair_proto_sim_margin', 'pair_proto_logit_margin', 'pair_proto_pos_anchor_logit', 'pair_proto_neg_anchor_logit', 'boundary_loss', 'boundary_pos_pull', 'boundary_hidden_pull', 'boundary_neg_push', 'boundary_ambiguous_logit', 'boundary_ambiguous_weight_mean', 'boundary_neg_weight_mean', 'boundary_hidden_weight_mean', 'boundary_pos_sim_mean', 'boundary_ambig_sim_mean', 'boundary_active', 'boundary_pos_anchor_logit', 'boundary_ambig_top_logit', 'dualview_loss', 'dualview_active', 'dualview_pos_pull', 'dualview_hidden_pull', 'dualview_neg_rank', 'dualview_neg_push', 'dualview_boundary_logit', 'dualview_view_agreement', 'dualview_neg_weight_mean', 'dualview_boundary_weight_mean', 'dualview_hidden_weight_mean', 'dualview_pos_support_mean', 'dualview_unl_support_mean', 'dualview_view_disagreement_mean', 'dualview_pos_anchor_logit', 'dualview_boundary_top_logit', 'dualview_tail_gate_mean', 'dualview_relative_far_mean', 'dualview_allowed_logit', 'dualview_late_boost', 'mode_gate_score', 'mode_gate_threshold_logit']
            writer = csv.DictWriter(f, fieldnames=fieldnames_long)
            writer.writeheader()
            for row in self.epoch_history:
                raw_out = {'epoch': row.get('epoch'), 'mode': 'raw', 'precision_t': row.get('precision_t'), 'recall_t': row.get('recall_t'), 'f1_t': row.get('f1_t'), 'threshold_logit': 0.0, 'cal_pos_anchor': row.get('cal_pos_anchor'), 'cal_neg_anchor': row.get('cal_neg_anchor'), 'cal_gap': row.get('cal_gap'), 'cal_alpha': row.get('cal_alpha'), 'cal_pu_score': row.get('cal_pu_score'), 'cal_anchor_eligible': row.get('cal_anchor_eligible'), 'cal_pos_memory_drop': row.get('cal_pos_memory_drop'), 'pu_checkpoint_score': row.get('pu_checkpoint_score'), 'pu_checkpoint_adjusted_score': row.get('pu_checkpoint_adjusted_score'), 'neg_tail_prob_mean': row.get('neg_tail_prob_mean'), 'rank_weight_active': row.get('rank_weight_active'), 'sr_unl_scale': row.get('sr_unl_scale'), 'sr_precision_gate': row.get('sr_precision_gate'), 'sr_recall_relief_gate': row.get('sr_recall_relief_gate'), 'proto_loss': row.get('proto_loss'), 'proto_rank': row.get('proto_rank'), 'proto_neg_push': row.get('proto_neg_push'), 'proto_hidden_pull': row.get('proto_hidden_pull'), 'proto_reliable_weight_mean': row.get('proto_reliable_weight_mean'), 'proto_hidden_weight_mean': row.get('proto_hidden_weight_mean'), 'proto_active': row.get('proto_active'), 'precision_residual_loss': row.get('precision_residual_loss'), 'precision_residual_active': row.get('precision_residual_active'), 'precision_residual_weight_mean': row.get('precision_residual_weight_mean'), 'precision_residual_far_weight_mean': row.get('precision_residual_far_weight_mean'), 'precision_residual_anchor_logit': row.get('precision_residual_anchor_logit'), 'precision_residual_top_logit': row.get('precision_residual_top_logit'), 'pair_proto_loss': row.get('pair_proto_loss'), 'pair_proto_active': row.get('pair_proto_active'), 'pair_proto_weight_mean': row.get('pair_proto_weight_mean'), 'pair_proto_sim_margin': row.get('pair_proto_sim_margin'), 'pair_proto_logit_margin': row.get('pair_proto_logit_margin'), 'pair_proto_pos_anchor_logit': row.get('pair_proto_pos_anchor_logit'), 'pair_proto_neg_anchor_logit': row.get('pair_proto_neg_anchor_logit'), 'boundary_loss': row.get('boundary_loss'), 'boundary_pos_pull': row.get('boundary_pos_pull'), 'boundary_hidden_pull': row.get('boundary_hidden_pull'), 'boundary_neg_push': row.get('boundary_neg_push'), 'boundary_ambiguous_logit': row.get('boundary_ambiguous_logit'), 'boundary_ambiguous_weight_mean': row.get('boundary_ambiguous_weight_mean'), 'boundary_neg_weight_mean': row.get('boundary_neg_weight_mean'), 'boundary_hidden_weight_mean': row.get('boundary_hidden_weight_mean'), 'boundary_pos_sim_mean': row.get('boundary_pos_sim_mean'), 'boundary_ambig_sim_mean': row.get('boundary_ambig_sim_mean'), 'boundary_active': row.get('boundary_active'), 'boundary_pos_anchor_logit': row.get('boundary_pos_anchor_logit'), 'boundary_ambig_top_logit': row.get('boundary_ambig_top_logit'), 'dualview_loss': row.get('dualview_loss'), 'dualview_active': row.get('dualview_active'), 'dualview_pos_pull': row.get('dualview_pos_pull'), 'dualview_hidden_pull': row.get('dualview_hidden_pull'), 'dualview_neg_rank': row.get('dualview_neg_rank'), 'dualview_neg_push': row.get('dualview_neg_push'), 'dualview_boundary_logit': row.get('dualview_boundary_logit'), 'dualview_view_agreement': row.get('dualview_view_agreement'), 'dualview_neg_weight_mean': row.get('dualview_neg_weight_mean'), 'dualview_boundary_weight_mean': row.get('dualview_boundary_weight_mean'), 'dualview_hidden_weight_mean': row.get('dualview_hidden_weight_mean'), 'dualview_pos_support_mean': row.get('dualview_pos_support_mean'), 'dualview_unl_support_mean': row.get('dualview_unl_support_mean'), 'dualview_view_disagreement_mean': row.get('dualview_view_disagreement_mean'), 'dualview_pos_anchor_logit': row.get('dualview_pos_anchor_logit'), 'dualview_boundary_top_logit': row.get('dualview_boundary_top_logit'), 'dualview_tail_gate_mean': row.get('dualview_tail_gate_mean'), 'dualview_relative_far_mean': row.get('dualview_relative_far_mean'), 'dualview_allowed_logit': row.get('dualview_allowed_logit'), 'dualview_late_boost': row.get('dualview_late_boost')}
                raw_cand = self._score_mode_gate_candidate(row, 'raw')
                raw_out['mode_gate_score'] = None if raw_cand is None else raw_cand.get('mode_gate_score')
                raw_out['mode_gate_threshold_logit'] = None if raw_cand is None else raw_cand.get('mode_gate_threshold_logit')
                writer.writerow(raw_out)
                for mode in ablation_modes:
                    col = f'f1_t_{mode}'
                    if col not in row:
                        continue
                    out = dict(raw_out)
                    out.update({'mode': mode, 'precision_t': row.get(f'precision_t_{mode}'), 'recall_t': row.get(f'recall_t_{mode}'), 'f1_t': row.get(f'f1_t_{mode}'), 'threshold_logit': row.get(f'threshold_logit_{mode}')})
                    cand = self._score_mode_gate_candidate(row, mode)
                    out['mode_gate_score'] = None if cand is None else cand.get('mode_gate_score')
                    out['mode_gate_threshold_logit'] = None if cand is None else cand.get('mode_gate_threshold_logit')
                    writer.writerow(out)
        best_s = max(self.epoch_history, key=lambda r: r['f1_s'])
        best_t = max(self.epoch_history, key=lambda r: r['f1_t'])
        cal_anchor_selected = self._select_cal_anchor_bank_row(self.epoch_history)
        pu_mode_gate_selected = self._select_pu_mode_gate_row(self.epoch_history)
        cal_summary = {}
        for mode in ablation_modes:
            col = f'f1_t_{mode}'
            rows_with_mode = [r for r in self.epoch_history if col in r]
            if not rows_with_mode:
                continue
            cal_summary[f'best_teacher_{mode}'] = max(rows_with_mode, key=lambda r: r[col])
            cal_summary[f'final_{mode}'] = rows_with_mode[-1]
        summary = {'final': self.epoch_history[-1], 'best_student': best_s, 'best_teacher': best_t, 'best_pu_selected': self._effective_pu_selection(), 'best_pu_selected_primary': self.best_pu_selection, 'best_pu_selected_fallback': self.best_pu_fallback_selection, 'best_cal_anchor_selected': cal_anchor_selected, 'best_pu_mode_gate_selected': pu_mode_gate_selected, 'ablation_modes': ['raw'] + ablation_modes + (['pu_mode_gate'] if self.mode_gate_enable else []), **cal_summary, 'meta': {'config_path': self.meta.get('config_path'), 'config_name': os.path.basename(self.meta.get('config_path', '')), 'random_seed': self.meta.get('random_seed'), 'split_seed': self.cfg_dataset['train']['params'].get('split_seed'), 'save_path': self.save_path, 'dataset_type': self.cfg_dataset['train']['type'], 'class_id': self.cfg_dataset['train']['params']['ccls'], 'trainer_type': self.cfg_trainer['type'], 'loss_type': self.cfg_loss_function['type'], 'model_type': self.cfg_model['type'], 'slow_teacher_used': self.use_slow_teacher, 'pu_switch_enable': self.pu_switch_enable, 'pu_select_enable': self.pu_select_enable, 'pu_select_strategy': self.pu_select_strategy, 'pu_select_score_tolerance': self.pu_select_score_tolerance, 'pu_select_cov_min': self.pu_select_cov_min, 'pu_select_anchor_buffer': self.pu_select_anchor_buffer, 'pu_select_rank_min': self.pu_select_rank_min, 'pu_select_switch_weight': self.pu_select_switch_weight, 'pu_select_rank_weight': self.pu_select_rank_weight, 'pu_select_cons_weight': self.pu_select_cons_weight, 'pu_select_epoch_weight': self.pu_select_epoch_weight, 'pu_select_adjusted_tolerance': self.pu_select_adjusted_tolerance, 'pu_select_prefer_latest': self.pu_select_prefer_latest, 'pu_select_fallback_enable': self.pu_select_fallback_enable, 'pu_select_fallback_cov_min': self.pu_select_fallback_cov_min, 'pu_select_fallback_score_tolerance': self.pu_select_fallback_score_tolerance, 'pu_select_fallback_rank_min': self.pu_select_fallback_rank_min, 'pu_select_fallback_adjusted_tolerance': self.pu_select_fallback_adjusted_tolerance, 'pu_select_fallback_use_only_if_no_primary': self.pu_select_fallback_use_only_if_no_primary, 'support_calibration_enable': self.support_calibration_enable, 'support_calibration_pos_quantile': self.support_calibration_pos_quantile, 'support_calibration_unl_quantile': self.support_calibration_unl_quantile, 'support_calibration_ema': self.support_calibration_ema, 'support_calibration_alpha_low': self.support_calibration_alpha_low, 'support_calibration_alpha_mid': self.support_calibration_alpha_mid, 'support_calibration_alpha_high': self.support_calibration_alpha_high, 'cal_pu_select_min_epoch': self.cal_pu_select_min_epoch, 'cal_pu_select_score_tolerance': self.cal_pu_select_score_tolerance, 'cal_pu_select_prefer_latest': self.cal_pu_select_prefer_latest, 'mode_gate_enable': self.mode_gate_enable, 'mode_gate_min_epoch': self.mode_gate_min_epoch, 'mode_gate_score_tolerance': self.mode_gate_score_tolerance, 'mode_gate_prefer_latest': self.mode_gate_prefer_latest, 'mode_gate_uses_test_labels': False, 'mode_gate_allowed_modes': self.mode_gate_allowed_modes, 'mode_gate_raw_preserve_enable': self.mode_gate_raw_preserve_enable, 'mode_gate_calibration_min_gain': self.mode_gate_calibration_min_gain, 'mode_gate_calibration_min_gap': self.mode_gate_calibration_min_gap, 'mode_gate_calibration_min_balance': self.mode_gate_calibration_min_balance, 'mode_gate_policy': self.mode_gate_policy, 'mode_gate_raw_first_enable': self.mode_gate_raw_first_enable, 'mode_gate_raw_first_min_gain': self.mode_gate_raw_first_min_gain, 'mode_gate_nonregression_calibration_min_gain': self.mode_gate_nonregression_calibration_min_gain, 'mode_gate_nonregression_same_epoch_margin': self.mode_gate_nonregression_same_epoch_margin, 'mode_gate_nonregression_min_gap': self.mode_gate_nonregression_min_gap, 'mode_gate_nonregression_min_balance': self.mode_gate_nonregression_min_balance, 'mode_gate_nonregression_low_threshold_floor': self.mode_gate_nonregression_low_threshold_floor, 'mode_gate_nonregression_max_neg_tail_for_low_threshold': self.mode_gate_nonregression_max_neg_tail_for_low_threshold, 'mode_gate_nonregression_max_precision_residual_weight': self.mode_gate_nonregression_max_precision_residual_weight, 'mode_gate_nonregression_require_nonnegative_pu_score': self.mode_gate_nonregression_require_nonnegative_pu_score, 'mode_gate_nonregression_min_memory_drop_for_cal': self.mode_gate_nonregression_min_memory_drop_for_cal}}
        with open(os.path.join(self.save_path, 'summary_metrics.json'), 'w') as f:
            json.dump(summary, f, indent=2)

    def _save_checkpoint(self):
        torch.save(self.model_s.state_dict(), os.path.join(self.save_path_s, 'checkpoint_s.pth'))
        torch.save(self.model_t.state_dict(), os.path.join(self.save_path_t, 'checkpoint_t.pth'))
        if self.model_t_slow is not None and self.save_path_t_slow is not None:
            torch.save(self.model_t_slow.state_dict(), os.path.join(self.save_path_t_slow, 'checkpoint_t_slow.pth'))

    def _maybe_update_pu_checkpoint(self):
        if not self.pu_select_enable or not self.epoch_history:
            return
        row = self.epoch_history[-1]
        epoch = int(row['epoch'])
        score = float(row.get('pu_checkpoint_score', float('-inf')))
        adjusted_score = float(row.get('pu_checkpoint_adjusted_score', score))
        eligible = float(row.get('pu_checkpoint_eligible', 0.0)) > 0.5
        running_best_raw = max(self.best_pu_checkpoint_raw_score, score)
        self.best_pu_checkpoint_raw_score = running_best_raw
        teacher_model = self.current_epoch_teacher_model if self.current_epoch_teacher_model is not None else self._active_teacher_model()
        primary_student_path = os.path.join(self.save_path_s, 'checkpoint_pu_best_s.pth')
        primary_teacher_path = os.path.join(self.save_path_t, 'checkpoint_pu_best_t.pth')
        primary_slow_path = None
        if self.model_t_slow is not None and self.save_path_t_slow is not None:
            primary_slow_path = os.path.join(self.save_path_t_slow, 'checkpoint_pu_best_t_slow.pth')
        if eligible:
            self.best_pu_selection, self.best_pu_selection_anchor_adjusted_score = self._update_best_pu_selection(self.best_pu_selection, self.best_pu_selection_anchor_adjusted_score, row=row, score=score, adjusted_score=adjusted_score, cov_threshold=self._compute_pu_select_cov_threshold(row), teacher_model=teacher_model, student_path=primary_student_path, teacher_path=primary_teacher_path, slow_teacher_path=primary_slow_path, adjusted_tolerance=self.pu_select_adjusted_tolerance, selection_mode='primary')
        if not self.pu_select_fallback_enable:
            return
        if self.pu_select_fallback_use_only_if_no_primary and self.best_pu_selection is not None:
            return
        fallback_eligible = self._is_pu_checkpoint_fallback_eligible(row, raw_score=score, epoch=epoch, running_best_raw=running_best_raw)
        if not fallback_eligible:
            return
        fallback_student_path = os.path.join(self.save_path_s, 'checkpoint_pu_fallback_s.pth')
        fallback_teacher_path = os.path.join(self.save_path_t, 'checkpoint_pu_fallback_t.pth')
        fallback_slow_path = None
        if self.model_t_slow is not None and self.save_path_t_slow is not None:
            fallback_slow_path = os.path.join(self.save_path_t_slow, 'checkpoint_pu_fallback_t_slow.pth')
        self.best_pu_fallback_selection, self.best_pu_fallback_selection_anchor_adjusted_score = self._update_best_pu_selection(self.best_pu_fallback_selection, self.best_pu_fallback_selection_anchor_adjusted_score, row=row, score=score, adjusted_score=adjusted_score, cov_threshold=self._compute_pu_select_fallback_cov_threshold(row), teacher_model=teacher_model, student_path=fallback_student_path, teacher_path=fallback_teacher_path, slow_teacher_path=fallback_slow_path, adjusted_tolerance=self.pu_select_fallback_adjusted_tolerance, selection_mode='fallback')

    def run(self, validation=True):
        self.save_path_s = os.path.join(self.save_path, 'model_s')
        self.save_path_t = os.path.join(self.save_path, 'model_t')
        self.save_path_t_slow = os.path.join(self.save_path, 'model_t_slow') if self.model_t_slow is not None else None
        os.makedirs(self.save_path_s, exist_ok=True)
        os.makedirs(self.save_path_t, exist_ok=True)
        if self.save_path_t_slow is not None:
            os.makedirs(self.save_path_t_slow, exist_ok=True)
        for model in [self.model_t, self.model_t_slow]:
            if model is None:
                continue
            for param in model.parameters():
                param.detach_()
                param.requires_grad = False
        use_tqdm = bool(int(os.environ.get('PULSE_USE_TQDM', '0')))
        epoch_iter = tqdm(list(range(self.cfg_trainer['params']['max_iters']))) if use_tqdm else range(self.cfg_trainer['params']['max_iters'])
        for i in epoch_iter:
            self._train(i)
            if validation:
                self._validation(i)
            extra_bits = []
            for name in self.extra_scalar_names:
                value = self.extra_recorders[name].scalar[-1]
                extra_bits.append(f'{name} {value:.4f}')
            logging_string = f'{i + 1} epoch, total {self.loss_recorder_total.scalar[-1]:.4f}, core {self.loss_recorder_core.scalar[-1]:.4f}, ' + ', '.join(extra_bits) + f', cons {self.cons_recorder.scalar[-1]:.4f}, teacher_source {self.current_epoch_teacher_source}, P_s {self.pre_recorder_s.scalar[-1]:.6f}, R_s {self.rec_recorder_s.scalar[-1]:.6f}, F1_s {self.f1_recorder_s.scalar[-1]:.6f}, P_t {self.pre_recorder_t.scalar[-1]:.6f}, R_t {self.rec_recorder_t.scalar[-1]:.6f}, F1_t {self.f1_recorder_t.scalar[-1]:.6f}'
            if self.support_calibration_enable and self.current_epoch_ablation_metrics:
                logging_string += f", F1_t_cal_adapt {self.current_epoch_ablation_metrics.get('f1_t_cal_adapt', 0.0):.6f}, F1_t_cal_mid {self.current_epoch_ablation_metrics.get('f1_t_cal_mid', 0.0):.6f}, F1_t_cal_recall {self.current_epoch_ablation_metrics.get('f1_t_cal_recall', 0.0):.6f}, F1_t_cal_precision {self.current_epoch_ablation_metrics.get('f1_t_cal_precision', 0.0):.6f}"
            if use_tqdm:
                epoch_iter.set_description(logging_string)
                tqdm.write(logging_string)
            else:
                print(logging_string)
            logging.info(logging_string)
            self._record_epoch_metrics(i)
            self._maybe_update_pu_checkpoint()
            self._dump_epoch_metrics()
            if self.pending_consolidation_activate:
                self.consolidation_active = True
                self.pending_consolidation_activate = False
        self._save_checkpoint()
        self._dump_epoch_metrics()
