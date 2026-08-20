import csv
import os
from typing import Dict, List
import torch
from torch import nn
from torch.optim import Adam
from tqdm import tqdm
from .data import build_rgb_dataloaders
from .objective import PULSELoss, TeacherStudentConsistency
from .model import SevenLayerCNN
from .utils import binary_metrics, choose_device, ensure_dir, save_json, set_seed, timestamp

class NullScheduler:

    def step(self) -> None:
        return None

class PULSETrainer:

    def __init__(self, cfg: Dict):
        self.cfg = cfg
        self.meta = cfg['meta']
        self.seed = int(self.meta.get('random_seed', 2333))
        set_seed(self.seed)
        self.device = choose_device()
        self.epoch_history: List[Dict] = []
        self.train_loader, self.test_loader, self.batch_sampler, self.dataset_info = build_rgb_dataloaders(cfg['dataset'], self.seed)
        self.model_s = SevenLayerCNN(**cfg['model']).to(self.device)
        self.model_t = SevenLayerCNN(**cfg['model']).to(self.device)
        self.model_t.load_state_dict(self.model_s.state_dict())
        for p in self.model_t.parameters():
            p.requires_grad_(False)
        self.method_name = 'PULSE'
        self.core_loss = PULSELoss(**cfg['method']['loss_params'])
        self.consistency = TeacherStudentConsistency(**cfg['method'].get('consistency_params', {}))
        self.max_epochs = int(cfg['trainer'].get('max_epochs', 100))
        self.eval_threshold = float(cfg['trainer'].get('eval_threshold', 0.5))
        self.optimizer = self._build_optimizer(cfg['optimizer'])
        self.scheduler = self._build_scheduler(cfg['scheduler'])
        self.beta = float(cfg['trainer'].get('beta', 0.2))
        self.consistency_warmup = int(cfg['trainer'].get('consistency_warmup', 0))
        self.ema_alpha = float(cfg['trainer'].get('ema_alpha', 0.99))
        self.ema_schedule = bool(cfg['trainer'].get('ema_schedule', False))
        self.ema_alpha_start = float(cfg['trainer'].get('ema_alpha_start', 0.95))
        self.ema_alpha_end = float(cfg['trainer'].get('ema_alpha_end', self.ema_alpha))
        self.enable_pu_modes = bool(cfg['trainer'].get('enable_pu_modes', self.method_name == 'PULSE'))
        self.mode_names = ['raw', 'cal_mid', 'cal_precision', 'cal_recall', 'cal_adapt']
        self.anchor_batches = int(cfg['trainer'].get('anchor_batches', 20))
        self.cal_pos_q = float(cfg['trainer'].get('cal_pos_q', 0.1))
        self.cal_neg_q = float(cfg['trainer'].get('cal_neg_q', 0.2))
        self.calibration_eps = float(cfg['trainer'].get('calibration_eps', 0.0001))
        self.cal_gap_min = float(cfg['trainer'].get('cal_gap_min', 0.05))
        self.selector_pos_tail_q = float(cfg['trainer'].get('selector_pos_tail_q', 0.1))
        self.selector_unl_lo_q = float(cfg['trainer'].get('selector_unl_lo_q', 0.1))
        self.selector_unl_hi_q = float(cfg['trainer'].get('selector_unl_hi_q', 0.9))
        self.selector_raw_tol = float(cfg['trainer'].get('selector_raw_tol', 0.05))
        self.selector_margin = float(cfg['trainer'].get('selector_margin', 0.01))
        self.selector_min_spread = float(cfg['trainer'].get('selector_min_spread', 0.02))
        self.selector_max_unl_high_frac = float(cfg['trainer'].get('selector_max_unl_high_frac', 0.95))
        self.selector_score_top_penalty = float(cfg['trainer'].get('selector_score_top_penalty', 0.25))
        self.save_path = self._build_save_path()
        ensure_dir(self.save_path)
        ensure_dir(os.path.join(self.save_path, 'model_s'))
        ensure_dir(os.path.join(self.save_path, 'model_t'))
        save_json(os.path.join(self.save_path, 'dataset_info.json'), self.dataset_info)
        save_json(os.path.join(self.save_path, 'config_snapshot.json'), self.cfg)

    def _build_optimizer(self, cfg_opt: Dict):
        if cfg_opt['type'] != 'Adam':
            raise ValueError(f"Unsupported optimizer type: {cfg_opt['type']}")
        return Adam(self.model_s.parameters(), lr=cfg_opt.get('lr', 3e-05), betas=tuple(cfg_opt.get('betas', (0.5, 0.99))), weight_decay=cfg_opt.get('weight_decay', 0.0))

    def _build_scheduler(self, cfg_sch: Dict):
        sch_type = cfg_sch.get('type', 'none')
        if sch_type not in ('none', 'constant', None):
            raise ValueError(f'Unsupported scheduler type: {sch_type}')
        return NullScheduler()

    def _build_save_path(self) -> str:
        run_name = self.meta.get('run_name', os.path.splitext(os.path.basename(self.meta.get('config_path', 'run')))[0])
        return os.path.join(self.meta.get('log_root', 'results/cifar10'), self.cfg['dataset']['name'], self.method_name, run_name, f'{timestamp()}_seed{self.seed}')

    def _current_ema_alpha(self, epoch: int) -> float:
        if not self.ema_schedule:
            return self.ema_alpha
        if self.max_epochs <= 1:
            return self.ema_alpha_end
        r = float(epoch) / float(self.max_epochs - 1)
        return self.ema_alpha_start + (self.ema_alpha_end - self.ema_alpha_start) * r

    def _update_teacher(self, epoch: int) -> None:
        alpha = self._current_ema_alpha(epoch)
        for p_t, p_s in zip(self.model_t.parameters(), self.model_s.parameters()):
            p_t.data.mul_(alpha).add_(p_s.data, alpha=1.0 - alpha)
        for b_t, b_s in zip(self.model_t.buffers(), self.model_s.buffers()):
            if torch.is_floating_point(b_t):
                b_t.data.mul_(alpha).add_(b_s.data, alpha=1.0 - alpha)
            else:
                b_t.data.copy_(b_s.data)

    @torch.no_grad()
    def _collect_pu_calibration_stats(self) -> Dict[str, float]:
        self.model_s.eval()
        self.model_t.eval()
        pos_logits = []
        unl_logits = []
        batches = 0
        for images, is_pos, is_unl, _ in self.train_loader:
            images = images.to(self.device)
            pos_mask = is_pos.to(self.device) > 0.5
            unl_mask = is_unl.to(self.device) > 0.5
            logits_t = self.model_t(images)
            if pos_mask.any():
                pos_logits.append(logits_t[pos_mask].detach().cpu())
            if unl_mask.any():
                unl_logits.append(logits_t[unl_mask].detach().cpu())
            batches += 1
            if batches >= self.anchor_batches:
                break
        if not pos_logits or not unl_logits:
            return {'cal_pos_anchor': 0.5, 'cal_neg_anchor': -0.5, 'cal_gap': 1.0}
        p = torch.cat(pos_logits).float()
        u = torch.cat(unl_logits).float()
        pos_anchor = torch.quantile(p, max(0.0, min(1.0, self.cal_pos_q))).item()
        neg_anchor = torch.quantile(u, max(0.0, min(1.0, self.cal_neg_q))).item()
        return {'cal_pos_anchor': float(pos_anchor), 'cal_neg_anchor': float(neg_anchor), 'cal_gap': float(pos_anchor - neg_anchor)}

    def _calibrate_logits_torch(self, logits: torch.Tensor, mode: str, stats: Dict[str, float]) -> torch.Tensor:
        if mode == 'raw' or float(stats.get('cal_gap', 0.0)) < self.cal_gap_min:
            return logits
        a_pos = float(stats['cal_pos_anchor'])
        a_neg = float(stats['cal_neg_anchor'])
        gap = max(float(stats['cal_gap']), self.calibration_eps)
        z = (logits - a_neg) / gap
        if mode == 'cal_mid':
            return 2.0 * z - 1.0
        if mode == 'cal_precision':
            return 2.35 * z - 1.45
        if mode == 'cal_recall':
            return 1.75 * z - 0.65
        if mode == 'cal_adapt':
            return 2.1 * z - 1.15
        raise ValueError(f'Unsupported mode: {mode}')

    @torch.no_grad()
    def _collect_mode_stats(self, cal_stats: Dict[str, float]) -> Dict[str, Dict[str, float]]:
        self.model_t.eval()
        pos_scores = {m: [] for m in self.mode_names}
        unl_scores = {m: [] for m in self.mode_names}
        batches = 0
        for images, is_pos, is_unl, _ in self.train_loader:
            images = images.to(self.device)
            pos_mask = is_pos.to(self.device) > 0.5
            unl_mask = is_unl.to(self.device) > 0.5
            logits_t = self.model_t(images)
            for mode in self.mode_names:
                probs = torch.sigmoid(self._calibrate_logits_torch(logits_t, mode, cal_stats))
                if pos_mask.any():
                    pos_scores[mode].append(probs[pos_mask].detach().cpu())
                if unl_mask.any():
                    unl_scores[mode].append(probs[unl_mask].detach().cpu())
            batches += 1
            if batches >= self.anchor_batches:
                break
        out: Dict[str, Dict[str, float]] = {}
        for mode in self.mode_names:
            p = torch.cat(pos_scores[mode]).float() if pos_scores[mode] else torch.tensor([0.0])
            u = torch.cat(unl_scores[mode]).float() if unl_scores[mode] else torch.tensor([0.0])
            pos_tail = torch.quantile(p, max(0.0, min(1.0, self.selector_pos_tail_q))).item()
            unl_lo = torch.quantile(u, max(0.0, min(1.0, self.selector_unl_lo_q))).item()
            unl_hi = torch.quantile(u, max(0.0, min(1.0, self.selector_unl_hi_q))).item()
            unl_mean = u.mean().item()
            unl_high = (u >= 0.5).float().mean().item()
            spread = max(0.0, unl_hi - unl_lo)
            score = 0.55 * pos_tail + 0.2 * (1.0 - unl_mean) + 0.15 * spread + 0.1 * (1.0 - unl_high) - self.selector_score_top_penalty * max(0.0, unl_high - self.selector_max_unl_high_frac)
            out[mode] = {'selector_pos_tail': float(pos_tail), 'selector_unl_mean': float(unl_mean), 'selector_unl_spread': float(spread), 'selector_unl_high_frac': float(unl_high), 'selector_score': float(score)}
        return out

    def _select_mode(self, cal_stats: Dict[str, float], mode_stats: Dict[str, Dict[str, float]]) -> str:
        if not self.enable_pu_modes or float(cal_stats.get('cal_gap', 0.0)) < self.cal_gap_min:
            return 'raw'
        raw = mode_stats['raw']
        best_mode = 'raw'
        best_score = raw['selector_score']
        for mode in ['cal_mid', 'cal_precision', 'cal_recall', 'cal_adapt']:
            st = mode_stats[mode]
            if st['selector_pos_tail'] < raw['selector_pos_tail'] - self.selector_raw_tol:
                continue
            if st['selector_unl_spread'] < self.selector_min_spread:
                continue
            if st['selector_unl_high_frac'] > self.selector_max_unl_high_frac:
                continue
            if st['selector_score'] > best_score + self.selector_margin:
                best_mode = mode
                best_score = st['selector_score']
        return best_mode

    @torch.no_grad()
    def evaluate_mode(self, model: nn.Module, mode: str, cal_stats: Dict[str, float]) -> Dict[str, float]:
        model.eval()
        probs_all = []
        labels_all = []
        for images, labels in self.test_loader:
            images = images.to(self.device)
            logits = model(images)
            logits = self._calibrate_logits_torch(logits, mode, cal_stats)
            probs_all.append(torch.sigmoid(logits).cpu())
            labels_all.append(labels.cpu())
        probs = torch.cat(probs_all).numpy()
        labels = torch.cat(labels_all).numpy().astype('int64')
        return binary_metrics(labels, probs, self.eval_threshold)

    def _hnq_cons(self, logits_s, logits_t, pos_mask, unl_mask):
        if self.consistency is None:
            return logits_s.new_tensor(0.0)
        return self.consistency(logits_s, logits_t, pos_mask, unl_mask)

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        self.batch_sampler.set_epoch(epoch)
        self.model_s.train()
        self.model_t.eval()
        sums: Dict[str, float] = {}
        n_iter = 0
        for images, is_pos, is_unl, _ in self.train_loader:
            images = images.to(self.device)
            pos_mask = is_pos.to(self.device) > 0.5
            unl_mask = is_unl.to(self.device) > 0.5
            logits_s, feat_s = self.model_s(images, return_feat=True)
            with torch.no_grad():
                logits_t = self.model_t(images)
            core_stats = self.core_loss(logits_s, logits_t, pos_mask, unl_mask, feat_s)
            cons = self._hnq_cons(logits_s, logits_t, pos_mask, unl_mask)
            beta = 0.0 if epoch < self.consistency_warmup else self.beta
            total = core_stats['loss'] + beta * cons
            self.optimizer.zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(self.model_s.parameters(), max_norm=5.0)
            self.optimizer.step()
            self._update_teacher(epoch)
            batch_vals = {'loss_core': float(core_stats['loss'].detach().cpu()), 'loss_total': float(total.detach().cpu()), 'cons': float(cons.detach().cpu())}
            for key, value in core_stats.items():
                if key != 'loss':
                    batch_vals[key] = float(value.detach().cpu())
            for key, value in batch_vals.items():
                sums[key] = sums.get(key, 0.0) + value
            n_iter += 1
        self.scheduler.step()
        for key in list(sums.keys()):
            sums[key] /= max(1, n_iter)
        return sums

    def run(self) -> None:
        bar = tqdm(range(self.max_epochs))
        for epoch in bar:
            train_stats = self.train_epoch(epoch)
            cal_stats = self._collect_pu_calibration_stats() if self.enable_pu_modes else {'cal_pos_anchor': 0.5, 'cal_neg_anchor': -0.5, 'cal_gap': 1.0}
            mode_stats = self._collect_mode_stats(cal_stats) if self.enable_pu_modes else {'raw': {'selector_score': 0.0, 'selector_pos_tail': 0.0, 'selector_unl_mean': 0.0, 'selector_unl_spread': 0.0, 'selector_unl_high_frac': 0.0}}
            selected_mode = self._select_mode(cal_stats, mode_stats)
            metrics_s = self.evaluate_mode(self.model_s, selected_mode, cal_stats)
            metrics_t = self.evaluate_mode(self.model_t, selected_mode, cal_stats)
            row = {'epoch': epoch + 1, 'eval_threshold': self.eval_threshold, **train_stats, 'selected_mode': selected_mode, 'cal_pos_anchor': cal_stats.get('cal_pos_anchor', 0.0), 'cal_neg_anchor': cal_stats.get('cal_neg_anchor', 0.0), 'cal_gap': cal_stats.get('cal_gap', 0.0), 'selector_score': mode_stats.get(selected_mode, {}).get('selector_score', 0.0), 'selector_pos_tail': mode_stats.get(selected_mode, {}).get('selector_pos_tail', 0.0), 'selector_unl_mean': mode_stats.get(selected_mode, {}).get('selector_unl_mean', 0.0), 'selector_unl_spread': mode_stats.get(selected_mode, {}).get('selector_unl_spread', 0.0), 'selector_unl_high_frac': mode_stats.get(selected_mode, {}).get('selector_unl_high_frac', 0.0), 'oa_s': metrics_s['oa'], 'precision_s': metrics_s['precision'], 'recall_s': metrics_s['recall'], 'f1_s': metrics_s['f1'], 'auc_s': metrics_s['auc'], 'oa_t': metrics_t['oa'], 'precision_t': metrics_t['precision'], 'recall_t': metrics_t['recall'], 'f1_t': metrics_t['f1'], 'auc_t': metrics_t['auc']}
            if self.enable_pu_modes:
                for mode in self.mode_names:
                    mt = self.evaluate_mode(self.model_t, mode, cal_stats)
                    row[f'oa_t_{mode}'] = mt['oa']
                    row[f'f1_t_{mode}'] = mt['f1']
                    row[f'precision_t_{mode}'] = mt['precision']
                    row[f'recall_t_{mode}'] = mt['recall']
                    row[f'selector_score_{mode}'] = mode_stats[mode]['selector_score']
                    row[f'selector_pos_tail_{mode}'] = mode_stats[mode]['selector_pos_tail']
                    row[f'selector_unl_high_frac_{mode}'] = mode_stats[mode]['selector_unl_high_frac']
            self.epoch_history.append(row)
            desc = f"{epoch + 1} epoch, total {row['loss_total']:.4f}, core {row['loss_core']:.4f}, OA_t {row['oa_t']:.4f}, F1_t {row['f1_t']:.4f}, mode {selected_mode}"
            if 'p_bce' in row:
                desc += f", p_bce {row['p_bce']:.4f}"
            if 'unl_mean' in row:
                desc += f", unl_mean {row['unl_mean']:.4f}"
            if 'qcov_pen' in row:
                desc += f", qcov {row['qcov_pen']:.4f}, hn {row.get('hn_excess', 0.0):.4f}, top {row.get('top_pen', 0.0):.4f}"
            bar.set_description(desc)
            tqdm.write(desc)
            self._dump_metrics()
        torch.save(self.model_s.state_dict(), os.path.join(self.save_path, 'model_s', 'checkpoint_s.pth'))
        torch.save(self.model_t.state_dict(), os.path.join(self.save_path, 'model_t', 'checkpoint_t.pth'))
        self._dump_metrics()

    def _dump_metrics(self) -> None:
        if not self.epoch_history:
            return
        json_path = os.path.join(self.save_path, 'epoch_metrics.json')
        csv_path = os.path.join(self.save_path, 'epoch_metrics.csv')
        save_json(json_path, self.epoch_history)
        keys = sorted({k for row in self.epoch_history for k in row.keys()})
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(self.epoch_history)
        best_teacher = max(self.epoch_history, key=lambda r: r['oa_t'])
        best_student = max(self.epoch_history, key=lambda r: r['oa_s'])
        selected_teacher = max(self.epoch_history, key=lambda r: r.get('selector_score', 0.0))
        best_by_mode = {}
        final_by_mode = {}
        mode_summary = {}
        if self.enable_pu_modes:
            for mode in self.mode_names:
                key = f'oa_t_{mode}'
                if key in self.epoch_history[-1]:
                    best_row = max(self.epoch_history, key=lambda r, kk=key: r.get(kk, -1.0))
                    best_by_mode[mode] = best_row
                    final_by_mode[mode] = self.epoch_history[-1]
                    mode_summary[mode] = {'best': best_row, 'final': self.epoch_history[-1]}
        summary = {'final': self.epoch_history[-1], 'best_teacher': best_teacher, 'best_student': best_student, 'selected_teacher': selected_teacher, 'best_by_mode': best_by_mode, 'final_by_mode': final_by_mode, 'mode_summary': mode_summary, 'meta': {'config_path': self.meta.get('config_path'), 'config_name': os.path.basename(self.meta.get('config_path', '')), 'seed': self.seed, 'device': str(self.device), 'dataset_name': self.cfg['dataset']['name'], 'method_name': self.method_name, 'run_name': self.meta.get('run_name'), 'save_path': self.save_path}, 'dataset_info': self.dataset_info}
        save_json(os.path.join(self.save_path, 'summary_metrics.json'), summary)
