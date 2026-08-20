import math
import torch
import torch.nn as nn
import torch.nn.functional as F
ZERO_KEYS = {'p_bce': 0.0, 'unl_mean': 0.0, 'compact': 0.0, 'cov_pen': 0.0, 'cov_value': 0.0, 'hn_excess': 0.0, 'hard_weight_mean': 0.0, 'pos_mean': 0.0, 'qtail': 0.0, 'neg_weight_mean': 0.0, 'hqr_rank': 0.0, 'neg_ref': 0.0, 'weak_pos_mean': 0.0, 'weak_pos_teacher_mean': 0.0, 'neg_tail_prob_mean': 0.0, 'adaptive_target': 0.0, 'rank_weight_active': 0.0, 'hn_weight_active': 0.0, 'teacher_anchor_target': 0.0, 'pu_score_proxy': 0.0, 'sr_unl_scale': 1.0, 'sr_precision_gate': 0.0, 'sr_recall_relief_gate': 0.0, 'sr_barrier_loss': 0.0, 'sr_memory_anchor': 0.0, 'proto_loss': 0.0, 'proto_rank': 0.0, 'proto_pos_pull': 0.0, 'proto_neg_push': 0.0, 'proto_hidden_pull': 0.0, 'proto_reliable_weight_mean': 0.0, 'proto_hidden_weight_mean': 0.0, 'proto_pos_sim_mean': 0.0, 'proto_neg_sim_mean': 0.0, 'proto_active': 0.0, 'precision_residual_loss': 0.0, 'precision_residual_active': 0.0, 'precision_residual_weight_mean': 0.0, 'precision_residual_far_weight_mean': 0.0, 'precision_residual_anchor_logit': 0.0, 'precision_residual_top_logit': 0.0, 'pair_proto_loss': 0.0, 'pair_proto_active': 0.0, 'pair_proto_weight_mean': 0.0, 'pair_proto_sim_margin': 0.0, 'pair_proto_logit_margin': 0.0, 'pair_proto_pos_anchor_logit': 0.0, 'pair_proto_neg_anchor_logit': 0.0, 'boundary_loss': 0.0, 'boundary_pos_pull': 0.0, 'boundary_hidden_pull': 0.0, 'boundary_neg_push': 0.0, 'boundary_ambiguous_logit': 0.0, 'boundary_ambiguous_weight_mean': 0.0, 'boundary_neg_weight_mean': 0.0, 'boundary_hidden_weight_mean': 0.0, 'boundary_pos_sim_mean': 0.0, 'boundary_ambig_sim_mean': 0.0, 'boundary_active': 0.0, 'boundary_pos_anchor_logit': 0.0, 'boundary_ambig_top_logit': 0.0, 'dualview_loss': 0.0, 'dualview_active': 0.0, 'dualview_pos_pull': 0.0, 'dualview_hidden_pull': 0.0, 'dualview_neg_rank': 0.0, 'dualview_neg_push': 0.0, 'dualview_boundary_logit': 0.0, 'dualview_view_agreement': 0.0, 'dualview_neg_weight_mean': 0.0, 'dualview_boundary_weight_mean': 0.0, 'dualview_hidden_weight_mean': 0.0, 'dualview_pos_support_mean': 0.0, 'dualview_unl_support_mean': 0.0, 'dualview_view_disagreement_mean': 0.0, 'dualview_pos_anchor_logit': 0.0, 'dualview_boundary_top_logit': 0.0, 'dualview_tail_gate_mean': 0.0, 'dualview_relative_far_mean': 0.0, 'dualview_allowed_logit': 0.0, 'dualview_late_boost': 0.0}
EPS = 1e-08

def _ensure_4d_mask(mask: torch.Tensor) -> torch.Tensor:
    if mask.dim() == 2:
        return mask.unsqueeze(0).unsqueeze(0).float()
    if mask.dim() == 3:
        return mask.unsqueeze(0).float()
    if mask.dim() == 4:
        return mask.float()
    raise ValueError(f'Unexpected mask shape: {tuple(mask.shape)}')

def _positive_compactness(feat: torch.Tensor, positive_mask_4d: torch.Tensor) -> torch.Tensor:
    if feat is None:
        return positive_mask_4d.new_tensor(0.0)
    pos_flat = positive_mask_4d.reshape(-1) > 0.5
    if int(pos_flat.sum().item()) <= 1:
        return feat.new_tensor(0.0)
    feat_flat = feat.permute(0, 2, 3, 1).reshape(-1, feat.shape[1])
    pos_feat = feat_flat[pos_flat]
    proto = pos_feat.mean(dim=0, keepdim=True)
    return ((pos_feat - proto) ** 2).mean()

def _topk_mean(values: torch.Tensor, fraction: float) -> torch.Tensor:
    flat = values.reshape(-1)
    if flat.numel() == 0:
        return values.new_tensor(0.0)
    frac = min(max(float(fraction), 1e-06), 1.0)
    k = max(1, int(math.ceil(frac * flat.numel())))
    topk, _ = torch.topk(flat, k=k, largest=True, sorted=False)
    return topk.mean()

def _base_terms(pred_student, positive_mask, unlabeled_mask, feat=None):
    positive_mask = _ensure_4d_mask(positive_mask)
    unlabeled_mask = _ensure_4d_mask(unlabeled_mask)
    prob_student = torch.sigmoid(pred_student)
    pos_count = torch.clamp(positive_mask.sum(), min=1.0)
    unl_count = torch.clamp(unlabeled_mask.sum(), min=1.0)
    p_bce = -(F.logsigmoid(pred_student) * positive_mask).sum() / pos_count
    unl_mean = (prob_student * unlabeled_mask).sum() / unl_count
    compact = _positive_compactness(feat, positive_mask)
    pos_vals = prob_student[positive_mask > 0.5]
    unl_vals = prob_student[unlabeled_mask > 0.5]
    pos_mean = pos_vals.mean() if pos_vals.numel() > 0 else prob_student.new_tensor(0.0)
    return {'positive_mask': positive_mask, 'unlabeled_mask': unlabeled_mask, 'prob_student': prob_student, 'p_bce': p_bce, 'unl_mean': unl_mean, 'compact': compact, 'pos_vals': pos_vals, 'unl_vals': unl_vals, 'pos_mean': pos_mean, 'unl_count': unl_count}

def _stats_dict(loss, **kwargs):
    out = {'loss': loss}
    for key, default in ZERO_KEYS.items():
        value = kwargs.get(key, None)
        if value is None:
            if isinstance(loss, torch.Tensor):
                out[key] = loss.detach().new_tensor(default)
            else:
                out[key] = torch.tensor(float(default))
        else:
            out[key] = value.detach() if isinstance(value, torch.Tensor) else value
    return out

class _SupportCore(nn.Module):

    def __init__(self, lambda_pos=1.0, lambda_unl=1.0, lambda_rank=0.55, lambda_compact=0.01, lambda_qcov=0.55, lambda_hnbarrier=0.035, q_tail=0.25, teacher_negative_threshold=0.25, teacher_negative_temperature=0.05, ranking_margin=0.4, ranking_temperature=8.0, teacher_anchor_margin=0.02, teacher_anchor_min=0.76, teacher_anchor_max=0.95, qcov_temperature=0.05, gate_unl_tail=0.1, gate_center=0.08, gate_scale=0.04, gate_floor=0.15, precision_tail_center=0.88, precision_tail_scale=0.05, recall_tail_center=0.62, recall_tail_scale=0.06, support_ready_margin=0.015, support_ready_scale=0.025, max_unl_relief=0.14, hard_negative_margin=0.55, hard_negative_temperature=0.08, barrier_warmup=25, barrier_ramp=60, anchor_memory_strength=0.2, anchor_memory_warmup=35, anchor_memory_min=0.82, anchor_memory_decay=0.999, anchor_memory_drop=0.075):
        super().__init__()
        self.lambda_pos = float(lambda_pos)
        self.lambda_unl = float(lambda_unl)
        self.lambda_rank = float(lambda_rank)
        self.lambda_compact = float(lambda_compact)
        self.lambda_qcov = float(lambda_qcov)
        self.lambda_hnbarrier = float(lambda_hnbarrier)
        self.q_tail = float(q_tail)
        self.teacher_negative_threshold = float(teacher_negative_threshold)
        self.teacher_negative_temperature = float(teacher_negative_temperature)
        self.ranking_margin = float(ranking_margin)
        self.ranking_temperature = float(ranking_temperature)
        self.teacher_anchor_margin = float(teacher_anchor_margin)
        self.teacher_anchor_min = float(teacher_anchor_min)
        self.teacher_anchor_max = float(teacher_anchor_max)
        self.qcov_temperature = float(qcov_temperature)
        self.gate_unl_tail = float(gate_unl_tail)
        self.gate_center = float(gate_center)
        self.gate_scale = float(gate_scale)
        self.gate_floor = float(gate_floor)
        self.precision_tail_center = float(precision_tail_center)
        self.precision_tail_scale = float(precision_tail_scale)
        self.recall_tail_center = float(recall_tail_center)
        self.recall_tail_scale = float(recall_tail_scale)
        self.support_ready_margin = float(support_ready_margin)
        self.support_ready_scale = float(support_ready_scale)
        self.max_unl_relief = float(max_unl_relief)
        self.hard_negative_margin = float(hard_negative_margin)
        self.hard_negative_temperature = float(hard_negative_temperature)
        self.barrier_warmup = int(barrier_warmup)
        self.barrier_ramp = int(max(1, barrier_ramp))
        self.anchor_memory_strength = float(anchor_memory_strength)
        self.anchor_memory_warmup = int(anchor_memory_warmup)
        self.anchor_memory_min = float(anchor_memory_min)
        self.anchor_memory_decay = float(anchor_memory_decay)
        self.anchor_memory_drop = float(anchor_memory_drop)
        self.current_epoch = 0
        self.max_iters = 1
        self.consolidation_active = False
        self._anchor_memory = None

    def set_training_state(self, epoch=0, max_iters=1, consolidation_active=False):
        self.current_epoch = int(epoch)
        self.max_iters = int(max(max_iters, 1))
        self.consolidation_active = bool(consolidation_active)

    def _warm_gate(self, device_tensor):
        epoch_num = self.current_epoch + 1
        if epoch_num <= self.barrier_warmup:
            return device_tensor.new_tensor(0.0)
        progress = min(1.0, max(0.0, float(epoch_num - self.barrier_warmup) / float(self.barrier_ramp)))
        return device_tensor.new_tensor(progress)

    def _update_anchor_memory(self, weak_teacher_scalar):
        if self.current_epoch + 1 < self.anchor_memory_warmup:
            return
        if not math.isfinite(weak_teacher_scalar):
            return
        if weak_teacher_scalar < self.anchor_memory_min:
            return
        if self._anchor_memory is None:
            self._anchor_memory = weak_teacher_scalar
        else:
            self._anchor_memory = max(self.anchor_memory_decay * self._anchor_memory, weak_teacher_scalar)

    def forward(self, pred_student, pred_teacher, positive_mask, unlabeled_mask, feat=None):
        if isinstance(pred_student, dict):
            pred_student = pred_student['main']
        if isinstance(pred_teacher, dict):
            pred_teacher = pred_teacher['main']
        base = _base_terms(pred_student, positive_mask, unlabeled_mask, feat=feat)
        prob_teacher = torch.sigmoid(pred_teacher.detach())
        pos_mask_flat = base['positive_mask'] > 0.5
        unl_mask_flat = base['unlabeled_mask'] > 0.5
        pos_teacher_vals = prob_teacher[pos_mask_flat]
        pos_student_probs = base['prob_student'][pos_mask_flat]
        pos_student_logits = pred_student[pos_mask_flat]
        unl_teacher_vals = prob_teacher[unl_mask_flat]
        unl_student_logits = pred_student[unl_mask_flat]
        if pos_teacher_vals.numel() == 0:
            raise RuntimeError('SelfRegHNQRMarginGate requires at least one positive sample in the batch.')
        if unl_teacher_vals.numel() == 0:
            raise RuntimeError('SelfRegHNQRMarginGate requires at least one unlabeled sample in the batch.')
        q_frac = min(max(float(self.q_tail), 1e-06), 1.0)
        k_pos = max(1, int(math.ceil(q_frac * pos_teacher_vals.numel())))
        weak_idx = torch.topk(pos_teacher_vals, k=k_pos, largest=False, sorted=False).indices
        weak_pos_probs = pos_student_probs[weak_idx]
        weak_pos_logits = pos_student_logits[weak_idx]
        weak_pos_teacher = pos_teacher_vals[weak_idx]
        teacher_neg_weight = torch.sigmoid((self.teacher_negative_threshold - unl_teacher_vals) / max(self.teacher_negative_temperature, 1e-06))
        neg_weight_mean = teacher_neg_weight.mean()
        alpha = max(self.ranking_temperature, 1e-06)
        log_w = torch.log(teacher_neg_weight.clamp_min(EPS))
        neg_ref = (torch.logsumexp(log_w + alpha * unl_student_logits, dim=0) - torch.logsumexp(log_w, dim=0)) / alpha
        raw_rank = F.softplus(self.ranking_margin + neg_ref - weak_pos_logits).mean()
        weak_pos_mean = weak_pos_probs.mean()
        weak_pos_teacher_mean = weak_pos_teacher.mean()
        unl_gate_tail_mean = _topk_mean(unl_teacher_vals, self.gate_unl_tail)
        teacher_margin = weak_pos_teacher_mean - unl_gate_tail_mean
        gate_scale = max(self.gate_scale, 1e-06)
        gate_raw = torch.sigmoid((teacher_margin - self.gate_center) / gate_scale)
        gate_floor = min(max(self.gate_floor, 0.0), 1.0)
        rank_gate = gate_floor + (1.0 - gate_floor) * gate_raw
        rank_loss = neg_weight_mean * raw_rank
        current_anchor = weak_pos_teacher_mean.detach() - self.teacher_anchor_margin
        with torch.no_grad():
            self._update_anchor_memory(float(weak_pos_teacher_mean.detach().cpu().item()))
        if self._anchor_memory is None or self.anchor_memory_strength <= 0.0:
            memory_tensor = base['prob_student'].new_tensor(0.0)
            anchor_target_raw = current_anchor
        else:
            memory_tensor = base['prob_student'].new_tensor(float(self._anchor_memory))
            memory_anchor = memory_tensor - self.anchor_memory_drop
            memory_target = torch.maximum(current_anchor, memory_anchor)
            mix = min(max(self.anchor_memory_strength, 0.0), 1.0)
            anchor_target_raw = (1.0 - mix) * current_anchor + mix * memory_target
        teacher_anchor_target = torch.clamp(anchor_target_raw, min=base['prob_student'].new_tensor(self.teacher_anchor_min), max=base['prob_student'].new_tensor(self.teacher_anchor_max))
        tau_q = max(self.qcov_temperature, 1e-06)
        qcov_pen = F.softplus((teacher_anchor_target - weak_pos_mean) / tau_q) * tau_q
        neg_tail_prob_mean = torch.sigmoid(neg_ref.detach())
        ready = torch.sigmoid((weak_pos_mean.detach() - (teacher_anchor_target.detach() - self.support_ready_margin)) / max(self.support_ready_scale, 1e-06))
        precision_gate = torch.sigmoid((neg_tail_prob_mean - self.precision_tail_center) / max(self.precision_tail_scale, 1e-06))
        recall_relief_gate = torch.sigmoid((self.recall_tail_center - neg_tail_prob_mean) / max(self.recall_tail_scale, 1e-06))
        warm = self._warm_gate(base['prob_student'])
        precision_gate = warm * ready * precision_gate
        recall_relief_gate = warm * ready * recall_relief_gate
        max_relief = min(max(self.max_unl_relief, 0.0), 0.5)
        unl_scale = base['prob_student'].new_tensor(1.0) - max_relief * recall_relief_gate
        hard_margin = min(max(self.hard_negative_margin, 1e-05), 1.0 - 1e-05)
        hard_logit = math.log(hard_margin / (1.0 - hard_margin))
        hard_temp = max(self.hard_negative_temperature, 1e-06)
        hard_barrier_each = F.softplus((unl_student_logits - hard_logit) / hard_temp) * hard_temp
        barrier_loss = (teacher_neg_weight * hard_barrier_each).sum() / teacher_neg_weight.sum().clamp_min(EPS)
        loss = self.lambda_pos * base['p_bce'] + self.lambda_unl * unl_scale * base['unl_mean'] + self.lambda_rank * rank_gate * rank_loss + self.lambda_hnbarrier * precision_gate * barrier_loss + self.lambda_compact * base['compact'] + self.lambda_qcov * qcov_pen
        pu_score_proxy = weak_pos_teacher_mean.detach() - neg_tail_prob_mean - 0.25 * torch.abs(weak_pos_teacher_mean.detach() - weak_pos_mean.detach())
        return _stats_dict(loss, p_bce=base['p_bce'], unl_mean=base['unl_mean'], compact=base['compact'], cov_pen=qcov_pen, cov_value=weak_pos_mean, hn_excess=precision_gate.detach() * barrier_loss.detach(), hard_weight_mean=neg_weight_mean, pos_mean=base['pos_mean'], qtail=weak_pos_mean, neg_weight_mean=neg_weight_mean, hqr_rank=rank_loss, neg_ref=neg_ref, weak_pos_mean=weak_pos_mean, weak_pos_teacher_mean=weak_pos_teacher_mean, neg_tail_prob_mean=neg_tail_prob_mean, adaptive_target=teacher_anchor_target, rank_weight_active=rank_gate, hn_weight_active=precision_gate, teacher_anchor_target=teacher_anchor_target, consolidation_active=base['prob_student'].new_tensor(0.0), pu_score_proxy=pu_score_proxy, sr_unl_scale=unl_scale, sr_precision_gate=precision_gate, sr_recall_relief_gate=recall_relief_gate, sr_barrier_loss=barrier_loss, sr_memory_anchor=memory_tensor)

class _PrototypeSupport(_SupportCore):

    def __init__(self, *args, lambda_proto=0.08, proto_warmup=40, proto_ramp=80, proto_ema=0.985, proto_neg_threshold=0.35, proto_neg_temperature=0.08, proto_sim_threshold=0.2, proto_sim_temperature=0.1, proto_margin=0.18, proto_push_temperature=0.1, proto_pos_pull_weight=0.1, proto_neg_push_weight=0.7, proto_rank_weight=1.0, proto_hidden_pull_weight=0.12, proto_hidden_threshold=0.72, proto_hidden_sim_threshold=0.45, proto_min_reliable_weight=0.02, proto_min_hidden_weight=0.02, proto_max_extra_scale=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.lambda_proto = float(lambda_proto)
        self.proto_warmup = int(proto_warmup)
        self.proto_ramp = int(max(1, proto_ramp))
        self.proto_ema = float(proto_ema)
        self.proto_neg_threshold = float(proto_neg_threshold)
        self.proto_neg_temperature = float(proto_neg_temperature)
        self.proto_sim_threshold = float(proto_sim_threshold)
        self.proto_sim_temperature = float(proto_sim_temperature)
        self.proto_margin = float(proto_margin)
        self.proto_push_temperature = float(proto_push_temperature)
        self.proto_pos_pull_weight = float(proto_pos_pull_weight)
        self.proto_neg_push_weight = float(proto_neg_push_weight)
        self.proto_rank_weight = float(proto_rank_weight)
        self.proto_hidden_pull_weight = float(proto_hidden_pull_weight)
        self.proto_hidden_threshold = float(proto_hidden_threshold)
        self.proto_hidden_sim_threshold = float(proto_hidden_sim_threshold)
        self.proto_min_reliable_weight = float(proto_min_reliable_weight)
        self.proto_min_hidden_weight = float(proto_min_hidden_weight)
        self.proto_max_extra_scale = float(proto_max_extra_scale)
        self.register_buffer('_proto_pos', torch.empty(0), persistent=False)
        self.register_buffer('_proto_neg', torch.empty(0), persistent=False)

    def _proto_warm_gate(self, ref):
        epoch_num = self.current_epoch + 1
        if epoch_num <= self.proto_warmup:
            return ref.new_tensor(0.0)
        progress = min(1.0, max(0.0, float(epoch_num - self.proto_warmup) / float(self.proto_ramp)))
        return ref.new_tensor(progress)

    def _resize_to_feat(self, tensor, feat, mode='nearest'):
        if tensor.shape[-2:] == feat.shape[-2:]:
            return tensor
        if mode == 'nearest':
            return F.interpolate(tensor.float(), size=feat.shape[-2:], mode='nearest')
        return F.interpolate(tensor.float(), size=feat.shape[-2:], mode='bilinear', align_corners=False)

    def _normalise_proto(self, x):
        return F.normalize(x, dim=0, eps=1e-06)

    def _update_proto_buffer(self, name, value):
        value = self._normalise_proto(value.detach())
        current = getattr(self, name)
        if current.numel() != value.numel():
            self._buffers[name] = value.clone()
            return value
        ema = min(max(self.proto_ema, 0.0), 0.99999)
        updated = self._normalise_proto(ema * current.detach() + (1.0 - ema) * value)
        self._buffers[name] = updated.clone()
        return updated

    def _prototype_terms(self, pred_student, pred_teacher, positive_mask, unlabeled_mask, feat):
        zero = pred_student.new_tensor(0.0)
        if feat is None or self.lambda_proto <= 0.0:
            return {'proto_loss': zero, 'proto_rank': zero, 'proto_pos_pull': zero, 'proto_neg_push': zero, 'proto_hidden_pull': zero, 'proto_reliable_weight_mean': zero, 'proto_hidden_weight_mean': zero, 'proto_pos_sim_mean': zero, 'proto_neg_sim_mean': zero, 'proto_active': zero}
        pos_mask = _ensure_4d_mask(positive_mask).to(pred_student.device)
        unl_mask = _ensure_4d_mask(unlabeled_mask).to(pred_student.device)
        pos_mask = self._resize_to_feat(pos_mask, feat, mode='nearest') > 0.5
        unl_mask = self._resize_to_feat(unl_mask, feat, mode='nearest') > 0.5
        teacher_logits = self._resize_to_feat(pred_teacher.detach(), feat, mode='bilinear')
        teacher_prob = torch.sigmoid(teacher_logits)
        feat_flat = F.normalize(feat.permute(0, 2, 3, 1).reshape(-1, feat.shape[1]), dim=1, eps=1e-06)
        pos_flat = pos_mask.reshape(-1)
        unl_flat = unl_mask.reshape(-1)
        if int(pos_flat.sum().item()) <= 1 or int(unl_flat.sum().item()) <= 1:
            return {'proto_loss': zero, 'proto_rank': zero, 'proto_pos_pull': zero, 'proto_neg_push': zero, 'proto_hidden_pull': zero, 'proto_reliable_weight_mean': zero, 'proto_hidden_weight_mean': zero, 'proto_pos_sim_mean': zero, 'proto_neg_sim_mean': zero, 'proto_active': zero}
        pos_feat = feat_flat[pos_flat]
        unl_feat = feat_flat[unl_flat]
        unl_teacher = teacher_prob.reshape(-1)[unl_flat]
        pos_proto_curr = self._normalise_proto(pos_feat.detach().mean(dim=0))
        with torch.no_grad():
            pos_proto_ema = self._update_proto_buffer('_proto_pos', pos_proto_curr)
        pos_anchor = pos_proto_ema.detach()
        sim_unl_pos_detached = torch.matmul(unl_feat.detach(), pos_anchor)
        score_weight = torch.sigmoid((self.proto_neg_threshold - unl_teacher.detach()) / max(self.proto_neg_temperature, 1e-06))
        geom_weight = torch.sigmoid((self.proto_sim_threshold - sim_unl_pos_detached) / max(self.proto_sim_temperature, 1e-06))
        reliable_weight = (score_weight * geom_weight).detach()
        reliable_weight_mean = reliable_weight.mean()
        if float(reliable_weight.sum().detach().cpu().item()) > 1e-06:
            neg_proto_curr = (reliable_weight[:, None] * unl_feat.detach()).sum(dim=0) / reliable_weight.sum().clamp_min(EPS)
            with torch.no_grad():
                neg_proto_ema = self._update_proto_buffer('_proto_neg', neg_proto_curr)
            neg_anchor = neg_proto_ema.detach()
        else:
            neg_anchor = None
        sim_pos_pos = torch.matmul(pos_feat, pos_anchor)
        sim_unl_pos = torch.matmul(unl_feat, pos_anchor)
        pos_sim_mean = sim_pos_pos.mean()
        neg_sim_mean = (reliable_weight * sim_unl_pos).sum() / reliable_weight.sum().clamp_min(EPS)
        temp = max(self.proto_push_temperature, 1e-06)
        proto_rank = F.softplus((self.proto_margin + neg_sim_mean - pos_sim_mean) / temp) * temp
        neg_push_each = F.softplus((sim_unl_pos - self.proto_sim_threshold) / temp) * temp
        proto_neg_push = (reliable_weight * neg_push_each).sum() / reliable_weight.sum().clamp_min(EPS)
        proto_pos_pull = torch.clamp(1.0 - sim_pos_pos, min=0.0).mean()
        hidden_score = torch.sigmoid((unl_teacher.detach() - self.proto_hidden_threshold) / max(self.proto_neg_temperature, 1e-06))
        hidden_geom = torch.sigmoid((sim_unl_pos_detached - self.proto_hidden_sim_threshold) / max(self.proto_sim_temperature, 1e-06))
        hidden_weight = (hidden_score * hidden_geom).detach()
        hidden_weight_mean = hidden_weight.mean()
        proto_hidden_pull = (hidden_weight * torch.clamp(1.0 - sim_unl_pos, min=0.0)).sum() / hidden_weight.sum().clamp_min(EPS)
        ready_rel = reliable_weight_mean / max(self.proto_min_reliable_weight, 1e-06)
        ready_hid = hidden_weight_mean / max(self.proto_min_hidden_weight, 1e-06)
        active = self._proto_warm_gate(pred_student) * torch.clamp(torch.maximum(ready_rel, 0.25 * ready_hid), 0.0, max(self.proto_max_extra_scale, 0.0))
        proto_loss = active * (self.proto_rank_weight * proto_rank + self.proto_neg_push_weight * proto_neg_push + self.proto_pos_pull_weight * proto_pos_pull + self.proto_hidden_pull_weight * proto_hidden_pull)
        return {'proto_loss': proto_loss, 'proto_rank': proto_rank, 'proto_pos_pull': proto_pos_pull, 'proto_neg_push': proto_neg_push, 'proto_hidden_pull': proto_hidden_pull, 'proto_reliable_weight_mean': reliable_weight_mean, 'proto_hidden_weight_mean': hidden_weight_mean, 'proto_pos_sim_mean': pos_sim_mean, 'proto_neg_sim_mean': neg_sim_mean, 'proto_active': active.detach()}

    def forward(self, pred_student, pred_teacher, positive_mask, unlabeled_mask, feat=None):
        stats = super().forward(pred_student, pred_teacher, positive_mask, unlabeled_mask, feat=feat)
        main_student = pred_student['main'] if isinstance(pred_student, dict) else pred_student
        main_teacher = pred_teacher['main'] if isinstance(pred_teacher, dict) else pred_teacher
        proto = self._prototype_terms(main_student, main_teacher, positive_mask, unlabeled_mask, feat)
        stats['loss'] = stats['loss'] + self.lambda_proto * proto['proto_loss']
        for key, value in proto.items():
            stats[key] = value.detach() if isinstance(value, torch.Tensor) else value
        return stats

class _PrecisionResidualSupport(_PrototypeSupport):

    def __init__(self, *args, lambda_precision_residual=0.055, precision_residual_warmup=120, precision_residual_ramp=120, precision_residual_prob_threshold=0.78, precision_residual_prob_temperature=0.08, precision_residual_proto_far_threshold=0.3, precision_residual_proto_temperature=0.1, precision_residual_margin=0.06, precision_residual_temperature=0.08, precision_residual_pos_quantile=0.25, precision_residual_min_weight=0.015, precision_residual_max_active=1.0, precision_residual_requires_proto=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.lambda_precision_residual = float(lambda_precision_residual)
        self.precision_residual_warmup = int(precision_residual_warmup)
        self.precision_residual_ramp = int(max(1, precision_residual_ramp))
        self.precision_residual_prob_threshold = float(precision_residual_prob_threshold)
        self.precision_residual_prob_temperature = float(precision_residual_prob_temperature)
        self.precision_residual_proto_far_threshold = float(precision_residual_proto_far_threshold)
        self.precision_residual_proto_temperature = float(precision_residual_proto_temperature)
        self.precision_residual_margin = float(precision_residual_margin)
        self.precision_residual_temperature = float(precision_residual_temperature)
        self.precision_residual_pos_quantile = float(precision_residual_pos_quantile)
        self.precision_residual_min_weight = float(precision_residual_min_weight)
        self.precision_residual_max_active = float(precision_residual_max_active)
        self.precision_residual_requires_proto = bool(precision_residual_requires_proto)

    def _precision_residual_warm_gate(self, ref):
        epoch_num = self.current_epoch + 1
        if epoch_num <= self.precision_residual_warmup:
            return ref.new_tensor(0.0)
        progress = min(1.0, max(0.0, float(epoch_num - self.precision_residual_warmup) / float(self.precision_residual_ramp)))
        return ref.new_tensor(progress)

    def _zero_precision_residual(self, ref):
        zero = ref.new_tensor(0.0)
        return {'precision_residual_loss': zero, 'precision_residual_active': zero, 'precision_residual_weight_mean': zero, 'precision_residual_far_weight_mean': zero, 'precision_residual_anchor_logit': zero, 'precision_residual_top_logit': zero}

    def _precision_residual_terms(self, pred_student, pred_teacher, positive_mask, unlabeled_mask, feat):
        if self.lambda_precision_residual <= 0.0:
            return self._zero_precision_residual(pred_student)
        if feat is None and self.precision_residual_requires_proto:
            return self._zero_precision_residual(pred_student)
        if feat is None:
            return self._zero_precision_residual(pred_student)
        pos_mask = _ensure_4d_mask(positive_mask).to(pred_student.device)
        unl_mask = _ensure_4d_mask(unlabeled_mask).to(pred_student.device)
        pos_mask = self._resize_to_feat(pos_mask, feat, mode='nearest') > 0.5
        unl_mask = self._resize_to_feat(unl_mask, feat, mode='nearest') > 0.5
        student_logits = self._resize_to_feat(pred_student, feat, mode='bilinear')
        teacher_logits = self._resize_to_feat(pred_teacher.detach(), feat, mode='bilinear')
        feat_flat = F.normalize(feat.permute(0, 2, 3, 1).reshape(-1, feat.shape[1]), dim=1, eps=1e-06)
        pos_flat = pos_mask.reshape(-1)
        unl_flat = unl_mask.reshape(-1)
        if int(pos_flat.sum().item()) <= 1 or int(unl_flat.sum().item()) <= 1:
            return self._zero_precision_residual(pred_student)
        pos_teacher_logits = teacher_logits.reshape(-1)[pos_flat]
        unl_teacher_logits = teacher_logits.reshape(-1)[unl_flat]
        unl_student_logits = student_logits.reshape(-1)[unl_flat]
        unl_teacher_prob = torch.sigmoid(unl_teacher_logits)
        unl_feat = feat_flat[unl_flat]
        q_frac = min(max(float(self.precision_residual_pos_quantile), 1e-06), 1.0)
        k_pos = max(1, int(math.ceil(q_frac * pos_teacher_logits.numel())))
        pos_anchor_logit = torch.topk(pos_teacher_logits, k=k_pos, largest=False, sorted=False).values.mean().detach()
        if self._proto_pos.numel() == feat.shape[1]:
            pos_anchor_vec = self._proto_pos.detach()
        else:
            pos_feat = feat_flat[pos_flat]
            pos_anchor_vec = self._normalise_proto(pos_feat.detach().mean(dim=0))
        sim_unl_pos = torch.matmul(unl_feat.detach(), pos_anchor_vec)
        far_weight = torch.sigmoid((self.precision_residual_proto_far_threshold - sim_unl_pos) / max(self.precision_residual_proto_temperature, 1e-06))
        spill_weight = torch.sigmoid((unl_teacher_prob.detach() - self.precision_residual_prob_threshold) / max(self.precision_residual_prob_temperature, 1e-06))
        residual_weight = (far_weight * spill_weight).detach()
        weight_mean = residual_weight.mean()
        far_mean = far_weight.mean()
        top_logit = _topk_mean(unl_student_logits.detach(), 0.1)
        temp = max(self.precision_residual_temperature, 1e-06)
        allowed_logit = pos_anchor_logit - self.precision_residual_margin
        each = F.softplus((unl_student_logits - allowed_logit) / temp) * temp
        residual_loss_raw = (residual_weight * each).sum() / residual_weight.sum().clamp_min(EPS)
        warm = self._precision_residual_warm_gate(pred_student)
        active = warm * torch.clamp(weight_mean / max(self.precision_residual_min_weight, 1e-06), 0.0, max(self.precision_residual_max_active, 0.0))
        residual_loss = active * residual_loss_raw
        return {'precision_residual_loss': residual_loss, 'precision_residual_active': active.detach(), 'precision_residual_weight_mean': weight_mean.detach(), 'precision_residual_far_weight_mean': far_mean.detach(), 'precision_residual_anchor_logit': pos_anchor_logit.detach(), 'precision_residual_top_logit': top_logit.detach()}

    def forward(self, pred_student, pred_teacher, positive_mask, unlabeled_mask, feat=None):
        stats = super().forward(pred_student, pred_teacher, positive_mask, unlabeled_mask, feat=feat)
        main_student = pred_student['main'] if isinstance(pred_student, dict) else pred_student
        main_teacher = pred_teacher['main'] if isinstance(pred_teacher, dict) else pred_teacher
        residual = self._precision_residual_terms(main_student, main_teacher, positive_mask, unlabeled_mask, feat)
        stats['loss'] = stats['loss'] + self.lambda_precision_residual * residual['precision_residual_loss']
        for key, value in residual.items():
            stats[key] = value.detach() if isinstance(value, torch.Tensor) else value
        return stats

class _PairPrototypeSupport(_PrecisionResidualSupport):

    def __init__(self, *args, lambda_pair_proto=0.075, pair_proto_warmup=90, pair_proto_ramp=130, pair_proto_neg_threshold=0.42, pair_proto_neg_temperature=0.08, pair_proto_far_threshold=0.35, pair_proto_far_temperature=0.1, pair_proto_margin=0.2, pair_proto_temperature=0.09, pair_proto_pos_quantile=0.2, pair_proto_min_weight=0.012, pair_proto_max_active=1.0, pair_proto_loss_cap=0.4, **kwargs):
        super().__init__(*args, **kwargs)
        self.lambda_pair_proto = float(lambda_pair_proto)
        self.pair_proto_warmup = int(pair_proto_warmup)
        self.pair_proto_ramp = int(max(1, pair_proto_ramp))
        self.pair_proto_neg_threshold = float(pair_proto_neg_threshold)
        self.pair_proto_neg_temperature = float(pair_proto_neg_temperature)
        self.pair_proto_far_threshold = float(pair_proto_far_threshold)
        self.pair_proto_far_temperature = float(pair_proto_far_temperature)
        self.pair_proto_margin = float(pair_proto_margin)
        self.pair_proto_temperature = float(pair_proto_temperature)
        self.pair_proto_pos_quantile = float(pair_proto_pos_quantile)
        self.pair_proto_min_weight = float(pair_proto_min_weight)
        self.pair_proto_max_active = float(pair_proto_max_active)
        self.pair_proto_loss_cap = float(pair_proto_loss_cap)

    def _pair_proto_warm_gate(self, ref):
        epoch_num = self.current_epoch + 1
        if epoch_num <= self.pair_proto_warmup:
            return ref.new_tensor(0.0)
        progress = min(1.0, max(0.0, float(epoch_num - self.pair_proto_warmup) / float(self.pair_proto_ramp)))
        return ref.new_tensor(progress)

    def _zero_pair_proto(self, ref):
        zero = ref.new_tensor(0.0)
        return {'pair_proto_loss': zero, 'pair_proto_active': zero, 'pair_proto_weight_mean': zero, 'pair_proto_sim_margin': zero, 'pair_proto_logit_margin': zero, 'pair_proto_pos_anchor_logit': zero, 'pair_proto_neg_anchor_logit': zero}

    def _pair_proto_terms(self, pred_student, pred_teacher, positive_mask, unlabeled_mask, feat):
        if self.lambda_pair_proto <= 0.0 or feat is None:
            return self._zero_pair_proto(pred_student)
        pos_mask = _ensure_4d_mask(positive_mask).to(pred_student.device)
        unl_mask = _ensure_4d_mask(unlabeled_mask).to(pred_student.device)
        pos_mask = self._resize_to_feat(pos_mask, feat, mode='nearest') > 0.5
        unl_mask = self._resize_to_feat(unl_mask, feat, mode='nearest') > 0.5
        teacher_logits = self._resize_to_feat(pred_teacher.detach(), feat, mode='bilinear')
        feat_flat = F.normalize(feat.permute(0, 2, 3, 1).reshape(-1, feat.shape[1]), dim=1, eps=1e-06)
        pos_flat = pos_mask.reshape(-1)
        unl_flat = unl_mask.reshape(-1)
        if int(pos_flat.sum().item()) <= 2 or int(unl_flat.sum().item()) <= 2:
            return self._zero_pair_proto(pred_student)
        pos_feat = feat_flat[pos_flat]
        unl_feat = feat_flat[unl_flat]
        teacher_flat = teacher_logits.reshape(-1)
        pos_teacher_logits = teacher_flat[pos_flat]
        unl_teacher_logits = teacher_flat[unl_flat]
        unl_prob = torch.sigmoid(unl_teacher_logits)
        if self._proto_pos.numel() == feat.shape[1]:
            pos_anchor = self._proto_pos.detach()
        else:
            pos_anchor = self._normalise_proto(pos_feat.detach().mean(dim=0))
        sim_pos = torch.matmul(pos_feat, pos_anchor)
        sim_unl = torch.matmul(unl_feat, pos_anchor)
        sim_unl_detached = sim_unl.detach()
        low_score_weight = torch.sigmoid((self.pair_proto_neg_threshold - unl_prob.detach()) / max(self.pair_proto_neg_temperature, 1e-06))
        far_weight = torch.sigmoid((self.pair_proto_far_threshold - sim_unl_detached) / max(self.pair_proto_far_temperature, 1e-06))
        pair_weight = (low_score_weight * far_weight).detach()
        weight_mean = pair_weight.mean()
        q_frac = min(max(float(self.pair_proto_pos_quantile), 1e-06), 1.0)
        k_pos_sim = max(1, int(math.ceil(q_frac * sim_pos.numel())))
        k_pos_logit = max(1, int(math.ceil(q_frac * pos_teacher_logits.numel())))
        pos_edge_sim = torch.topk(sim_pos, k=k_pos_sim, largest=False, sorted=False).values.mean()
        pos_edge_logit = torch.topk(pos_teacher_logits, k=k_pos_logit, largest=False, sorted=False).values.mean()
        neg_edge_sim = (pair_weight * sim_unl).sum() / pair_weight.sum().clamp_min(EPS)
        neg_edge_logit = (pair_weight * unl_teacher_logits).sum() / pair_weight.sum().clamp_min(EPS)
        temp = max(self.pair_proto_temperature, 1e-06)
        sim_margin = self.pair_proto_margin + neg_edge_sim - pos_edge_sim
        logit_margin = self.pair_proto_margin + neg_edge_logit - pos_edge_logit
        pair_loss_raw = F.softplus(sim_margin / temp) * temp
        if self.pair_proto_loss_cap > 0:
            pair_loss_raw = torch.clamp(pair_loss_raw, max=self.pair_proto_loss_cap)
        warm = self._pair_proto_warm_gate(pred_student)
        active = warm * torch.clamp(weight_mean / max(self.pair_proto_min_weight, 1e-06), 0.0, max(self.pair_proto_max_active, 0.0))
        pair_loss = active * pair_loss_raw
        return {'pair_proto_loss': pair_loss, 'pair_proto_active': active.detach(), 'pair_proto_weight_mean': weight_mean.detach(), 'pair_proto_sim_margin': sim_margin.detach(), 'pair_proto_logit_margin': logit_margin.detach(), 'pair_proto_pos_anchor_logit': pos_edge_logit.detach(), 'pair_proto_neg_anchor_logit': neg_edge_logit.detach()}

    def forward(self, pred_student, pred_teacher, positive_mask, unlabeled_mask, feat=None):
        stats = super().forward(pred_student, pred_teacher, positive_mask, unlabeled_mask, feat=feat)
        main_student = pred_student['main'] if isinstance(pred_student, dict) else pred_student
        main_teacher = pred_teacher['main'] if isinstance(pred_teacher, dict) else pred_teacher
        pair = self._pair_proto_terms(main_student, main_teacher, positive_mask, unlabeled_mask, feat)
        stats['loss'] = stats['loss'] + self.lambda_pair_proto * pair['pair_proto_loss']
        for key, value in pair.items():
            stats[key] = value.detach() if isinstance(value, torch.Tensor) else value
        return stats

class _BoundarySupport(_PairPrototypeSupport):

    def __init__(self, *args, lambda_boundary=0.09, boundary_warmup=80, boundary_ramp=140, boundary_high_prob_threshold=0.72, boundary_high_prob_temperature=0.08, boundary_low_prob_threshold=0.38, boundary_low_prob_temperature=0.08, boundary_far_threshold=0.38, boundary_close_threshold=0.52, boundary_sim_temperature=0.1, boundary_margin=0.14, boundary_temperature=0.08, boundary_pos_quantile=0.2, boundary_pos_pull_weight=0.1, boundary_hidden_pull_weight=0.1, boundary_neg_push_weight=0.4, boundary_ambiguous_logit_weight=0.85, boundary_min_ambiguous_weight=0.01, boundary_min_neg_weight=0.01, boundary_max_active=1.0, boundary_loss_cap=0.6, **kwargs):
        super().__init__(*args, **kwargs)
        self.lambda_boundary = float(lambda_boundary)
        self.boundary_warmup = int(boundary_warmup)
        self.boundary_ramp = int(max(1, boundary_ramp))
        self.boundary_high_prob_threshold = float(boundary_high_prob_threshold)
        self.boundary_high_prob_temperature = float(boundary_high_prob_temperature)
        self.boundary_low_prob_threshold = float(boundary_low_prob_threshold)
        self.boundary_low_prob_temperature = float(boundary_low_prob_temperature)
        self.boundary_far_threshold = float(boundary_far_threshold)
        self.boundary_close_threshold = float(boundary_close_threshold)
        self.boundary_sim_temperature = float(boundary_sim_temperature)
        self.boundary_margin = float(boundary_margin)
        self.boundary_temperature = float(boundary_temperature)
        self.boundary_pos_quantile = float(boundary_pos_quantile)
        self.boundary_pos_pull_weight = float(boundary_pos_pull_weight)
        self.boundary_hidden_pull_weight = float(boundary_hidden_pull_weight)
        self.boundary_neg_push_weight = float(boundary_neg_push_weight)
        self.boundary_ambiguous_logit_weight = float(boundary_ambiguous_logit_weight)
        self.boundary_min_ambiguous_weight = float(boundary_min_ambiguous_weight)
        self.boundary_min_neg_weight = float(boundary_min_neg_weight)
        self.boundary_max_active = float(boundary_max_active)
        self.boundary_loss_cap = float(boundary_loss_cap)

    def _boundary_warm_gate(self, ref):
        epoch_num = self.current_epoch + 1
        if epoch_num <= self.boundary_warmup:
            return ref.new_tensor(0.0)
        progress = min(1.0, max(0.0, float(epoch_num - self.boundary_warmup) / float(self.boundary_ramp)))
        return ref.new_tensor(progress)

    def _zero_boundary(self, ref):
        zero = ref.new_tensor(0.0)
        return {'boundary_loss': zero, 'boundary_pos_pull': zero, 'boundary_hidden_pull': zero, 'boundary_neg_push': zero, 'boundary_ambiguous_logit': zero, 'boundary_ambiguous_weight_mean': zero, 'boundary_neg_weight_mean': zero, 'boundary_hidden_weight_mean': zero, 'boundary_pos_sim_mean': zero, 'boundary_ambig_sim_mean': zero, 'boundary_active': zero, 'boundary_pos_anchor_logit': zero, 'boundary_ambig_top_logit': zero}

    def _boundary_terms(self, pred_student, pred_teacher, positive_mask, unlabeled_mask, feat):
        if self.lambda_boundary <= 0.0 or feat is None:
            return self._zero_boundary(pred_student)
        pos_mask = _ensure_4d_mask(positive_mask).to(pred_student.device)
        unl_mask = _ensure_4d_mask(unlabeled_mask).to(pred_student.device)
        pos_mask = self._resize_to_feat(pos_mask, feat, mode='nearest') > 0.5
        unl_mask = self._resize_to_feat(unl_mask, feat, mode='nearest') > 0.5
        student_logits = self._resize_to_feat(pred_student, feat, mode='bilinear')
        teacher_logits = self._resize_to_feat(pred_teacher.detach(), feat, mode='bilinear')
        feat_flat = F.normalize(feat.permute(0, 2, 3, 1).reshape(-1, feat.shape[1]), dim=1, eps=1e-06)
        pos_flat = pos_mask.reshape(-1)
        unl_flat = unl_mask.reshape(-1)
        if int(pos_flat.sum().item()) <= 2 or int(unl_flat.sum().item()) <= 2:
            return self._zero_boundary(pred_student)
        pos_feat = feat_flat[pos_flat]
        unl_feat = feat_flat[unl_flat]
        teacher_flat = teacher_logits.reshape(-1)
        student_flat = student_logits.reshape(-1)
        pos_teacher_logits = teacher_flat[pos_flat]
        unl_teacher_logits = teacher_flat[unl_flat]
        unl_student_logits = student_flat[unl_flat]
        unl_prob = torch.sigmoid(unl_teacher_logits)
        if self._proto_pos.numel() == feat.shape[1]:
            pos_anchor = self._proto_pos.detach()
        else:
            pos_anchor = self._normalise_proto(pos_feat.detach().mean(dim=0))
        sim_pos = torch.matmul(pos_feat, pos_anchor)
        sim_unl = torch.matmul(unl_feat, pos_anchor)
        sim_unl_det = sim_unl.detach()
        high_score = torch.sigmoid((unl_prob.detach() - self.boundary_high_prob_threshold) / max(self.boundary_high_prob_temperature, 1e-06))
        low_score = torch.sigmoid((self.boundary_low_prob_threshold - unl_prob.detach()) / max(self.boundary_low_prob_temperature, 1e-06))
        far_from_pos = torch.sigmoid((self.boundary_far_threshold - sim_unl_det) / max(self.boundary_sim_temperature, 1e-06))
        close_to_pos = torch.sigmoid((sim_unl_det - self.boundary_close_threshold) / max(self.boundary_sim_temperature, 1e-06))
        neg_weight = (low_score * far_from_pos).detach()
        hidden_weight = (high_score * close_to_pos).detach()
        ambiguous_weight = (high_score * far_from_pos).detach()
        neg_mean = neg_weight.mean()
        hidden_mean = hidden_weight.mean()
        ambiguous_mean = ambiguous_weight.mean()
        q_frac = min(max(float(self.boundary_pos_quantile), 1e-06), 1.0)
        k_pos = max(1, int(math.ceil(q_frac * pos_teacher_logits.numel())))
        pos_anchor_logit = torch.topk(pos_teacher_logits, k=k_pos, largest=False, sorted=False).values.mean().detach()
        temp = max(self.boundary_temperature, 1e-06)
        pos_pull = torch.clamp(1.0 - sim_pos, min=0.0).pow(2).mean()
        hidden_pull = (hidden_weight * torch.clamp(1.0 - sim_unl, min=0.0).pow(2)).sum() / hidden_weight.sum().clamp_min(EPS)
        neg_push_each = F.softplus((sim_unl - self.boundary_far_threshold) / temp) * temp
        neg_push = (neg_weight * neg_push_each).sum() / neg_weight.sum().clamp_min(EPS)
        allowed_logit = pos_anchor_logit - self.boundary_margin
        ambiguous_each = F.softplus((unl_student_logits - allowed_logit) / temp) * temp
        ambiguous_logit = (ambiguous_weight * ambiguous_each).sum() / ambiguous_weight.sum().clamp_min(EPS)
        ambig_sim_mean = (ambiguous_weight * sim_unl).sum() / ambiguous_weight.sum().clamp_min(EPS)
        ambig_top_logit = (ambiguous_weight * unl_student_logits.detach()).sum() / ambiguous_weight.sum().clamp_min(EPS)
        raw_loss = self.boundary_pos_pull_weight * pos_pull + self.boundary_hidden_pull_weight * hidden_pull + self.boundary_neg_push_weight * neg_push + self.boundary_ambiguous_logit_weight * ambiguous_logit
        if self.boundary_loss_cap > 0:
            raw_loss = torch.clamp(raw_loss, max=self.boundary_loss_cap)
        active_signal = torch.maximum(ambiguous_mean / max(self.boundary_min_ambiguous_weight, 1e-06), 0.5 * neg_mean / max(self.boundary_min_neg_weight, 1e-06))
        active = self._boundary_warm_gate(pred_student) * torch.clamp(active_signal, 0.0, max(self.boundary_max_active, 0.0))
        boundary_loss = active * raw_loss
        return {'boundary_loss': boundary_loss, 'boundary_pos_pull': pos_pull.detach(), 'boundary_hidden_pull': hidden_pull.detach(), 'boundary_neg_push': neg_push.detach(), 'boundary_ambiguous_logit': ambiguous_logit.detach(), 'boundary_ambiguous_weight_mean': ambiguous_mean.detach(), 'boundary_neg_weight_mean': neg_mean.detach(), 'boundary_hidden_weight_mean': hidden_mean.detach(), 'boundary_pos_sim_mean': sim_pos.mean().detach(), 'boundary_ambig_sim_mean': ambig_sim_mean.detach(), 'boundary_active': active.detach(), 'boundary_pos_anchor_logit': pos_anchor_logit.detach(), 'boundary_ambig_top_logit': ambig_top_logit.detach()}

    def forward(self, pred_student, pred_teacher, positive_mask, unlabeled_mask, feat=None):
        stats = super().forward(pred_student, pred_teacher, positive_mask, unlabeled_mask, feat=feat)
        main_student = pred_student['main'] if isinstance(pred_student, dict) else pred_student
        main_teacher = pred_teacher['main'] if isinstance(pred_teacher, dict) else pred_teacher
        boundary = self._boundary_terms(main_student, main_teacher, positive_mask, unlabeled_mask, feat)
        stats['loss'] = stats['loss'] + self.lambda_boundary * boundary['boundary_loss']
        for key, value in boundary.items():
            stats[key] = value.detach() if isinstance(value, torch.Tensor) else value
        return stats

class _DualViewSupport(_BoundarySupport):

    def __init__(self, *args, lambda_dualview=0.085, dualview_warmup=70, dualview_ramp=150, dualview_num_pos_prototypes=3, dualview_ema=0.985, dualview_low_prob_threshold=0.42, dualview_low_prob_temperature=0.08, dualview_high_prob_threshold=0.74, dualview_high_prob_temperature=0.08, dualview_far_threshold=0.34, dualview_close_threshold=0.5, dualview_sim_temperature=0.1, dualview_margin=0.18, dualview_temperature=0.08, dualview_pos_quantile=0.2, dualview_pos_pull_weight=0.08, dualview_hidden_pull_weight=0.1, dualview_neg_rank_weight=0.65, dualview_neg_push_weight=0.35, dualview_boundary_logit_weight=0.55, dualview_view_agreement_weight=0.06, dualview_min_neg_weight=0.012, dualview_min_boundary_weight=0.01, dualview_max_active=1.0, dualview_loss_cap=0.55, dualview_student_teacher_agree_temperature=0.12, **kwargs):
        super().__init__(*args, **kwargs)
        self.lambda_dualview = float(lambda_dualview)
        self.dualview_warmup = int(dualview_warmup)
        self.dualview_ramp = int(max(1, dualview_ramp))
        self.dualview_num_pos_prototypes = int(max(1, dualview_num_pos_prototypes))
        self.dualview_ema = float(dualview_ema)
        self.dualview_num_pos_prototypes = int(max(1, dualview_num_pos_prototypes))
        self.dualview_student_teacher_agree_temperature = float(dualview_student_teacher_agree_temperature)
        self.dualview_low_prob_threshold = float(dualview_low_prob_threshold)
        self.dualview_low_prob_temperature = float(dualview_low_prob_temperature)
        self.dualview_high_prob_threshold = float(dualview_high_prob_threshold)
        self.dualview_high_prob_temperature = float(dualview_high_prob_temperature)
        self.dualview_far_threshold = float(dualview_far_threshold)
        self.dualview_close_threshold = float(dualview_close_threshold)
        self.dualview_sim_temperature = float(dualview_sim_temperature)
        self.dualview_margin = float(dualview_margin)
        self.dualview_temperature = float(dualview_temperature)
        self.dualview_pos_quantile = float(dualview_pos_quantile)
        self.dualview_pos_pull_weight = float(dualview_pos_pull_weight)
        self.dualview_hidden_pull_weight = float(dualview_hidden_pull_weight)
        self.dualview_neg_rank_weight = float(dualview_neg_rank_weight)
        self.dualview_neg_push_weight = float(dualview_neg_push_weight)
        self.dualview_boundary_logit_weight = float(dualview_boundary_logit_weight)
        self.dualview_view_agreement_weight = float(dualview_view_agreement_weight)
        self.dualview_min_neg_weight = float(dualview_min_neg_weight)
        self.dualview_min_boundary_weight = float(dualview_min_boundary_weight)
        self.dualview_max_active = float(dualview_max_active)
        self.dualview_loss_cap = float(dualview_loss_cap)
        self.dualview_student_teacher_agree_temperature = float(dualview_student_teacher_agree_temperature)
        self.register_buffer('_dualview_pos_a', torch.empty(0), persistent=False)
        self.register_buffer('_dualview_pos_b', torch.empty(0), persistent=False)

    def _main_feat_from_any(self, feat):
        if isinstance(feat, dict):
            return feat.get('main', feat.get('boundary', None))
        return feat

    def _dualview_views(self, feat):
        if isinstance(feat, dict):
            main = feat.get('main', feat.get('boundary', None))
            a = feat.get('spectral', main)
            b = feat.get('spatial', main)
            return (main, a, b)
        if feat is None:
            return (None, None, None)
        ch = int(feat.shape[1])
        if ch >= 2:
            mid = max(1, ch // 2)
            return (feat, feat[:, :mid], feat[:, mid:])
        return (feat, feat, feat)

    def _dualview_warm_gate(self, ref):
        epoch_num = self.current_epoch + 1
        if epoch_num <= self.dualview_warmup:
            return ref.new_tensor(0.0)
        progress = min(1.0, max(0.0, float(epoch_num - self.dualview_warmup) / float(self.dualview_ramp)))
        return ref.new_tensor(progress)

    def _zero_dualview(self, ref):
        zero = ref.new_tensor(0.0)
        return {'dualview_loss': zero, 'dualview_active': zero, 'dualview_pos_pull': zero, 'dualview_hidden_pull': zero, 'dualview_neg_rank': zero, 'dualview_neg_push': zero, 'dualview_boundary_logit': zero, 'dualview_view_agreement': zero, 'dualview_neg_weight_mean': zero, 'dualview_boundary_weight_mean': zero, 'dualview_hidden_weight_mean': zero, 'dualview_pos_support_mean': zero, 'dualview_unl_support_mean': zero, 'dualview_view_disagreement_mean': zero, 'dualview_pos_anchor_logit': zero, 'dualview_boundary_top_logit': zero}

    def _normalise_rows(self, x):
        return F.normalize(x, dim=1, eps=1e-06)

    def _proto_matrix(self, pos_feat, pos_logits, k):
        n = int(pos_feat.shape[0])
        if n <= 0:
            return pos_feat
        k = max(1, min(int(k), n))
        order = torch.argsort(pos_logits.detach())
        chunks = torch.chunk(order, k)
        protos = []
        for idx in chunks:
            if idx.numel() > 0:
                protos.append(pos_feat[idx].detach().mean(dim=0))
        if not protos:
            protos = [pos_feat.detach().mean(dim=0)]
        return self._normalise_rows(torch.stack(protos, dim=0))

    def _update_proto_matrix(self, name, value):
        value = self._normalise_rows(value.detach())
        current = getattr(self, name)
        if current.numel() != value.numel() or tuple(current.shape) != tuple(value.shape):
            self._buffers[name] = value.clone()
            return value
        ema = min(max(self.dualview_ema, 0.0), 0.99999)
        updated = self._normalise_rows(ema * current.detach() + (1.0 - ema) * value)
        self._buffers[name] = updated.clone()
        return updated

    def _support(self, feat, protos):
        return torch.matmul(feat, protos.t()).max(dim=1).values

    def forward(self, pred_student, pred_teacher, positive_mask, unlabeled_mask, feat=None):
        main_feat = self._main_feat_from_any(feat)
        stats = super().forward(pred_student, pred_teacher, positive_mask, unlabeled_mask, feat=main_feat)
        main_student = pred_student['main'] if isinstance(pred_student, dict) else pred_student
        main_teacher = pred_teacher['main'] if isinstance(pred_teacher, dict) else pred_teacher
        dualview = self._dualview_terms(main_student, main_teacher, positive_mask, unlabeled_mask, feat)
        stats['loss'] = stats['loss'] + self.lambda_dualview * dualview['dualview_loss']
        for key, value in dualview.items():
            stats[key] = value.detach() if isinstance(value, torch.Tensor) else value
        return stats

class _AdaptiveDualViewSupport(_DualViewSupport):

    def __init__(self, *args, dualview_boundary_tail_fraction=0.14, dualview_boundary_tail_temperature=0.09, dualview_boundary_support_margin=0.08, dualview_boundary_agreement_floor=0.3, dualview_boundary_tail_mix=0.7, dualview_boundary_allowed_logit=0.0, dualview_boundary_allowed_from_anchor=False, dualview_boundary_min_active_mean=0.006, dualview_late_precision_start=0.42, dualview_late_precision_width=0.1, dualview_late_precision_boost=0.55, dualview_boundary_loss_boost=1.2, dualview_boundary_support_push_weight=0.22, dualview_loss_cap=0.72, **kwargs):
        kwargs.setdefault('lambda_dualview', 0.13)
        kwargs.setdefault('dualview_warmup', 40)
        kwargs.setdefault('dualview_ramp', 120)
        kwargs.setdefault('dualview_num_pos_prototypes', 4)
        kwargs.setdefault('dualview_high_prob_threshold', 0.66)
        kwargs.setdefault('dualview_high_prob_temperature', 0.1)
        kwargs.setdefault('dualview_far_threshold', 0.4)
        kwargs.setdefault('dualview_close_threshold', 0.46)
        kwargs.setdefault('dualview_margin', 0.2)
        kwargs.setdefault('dualview_neg_rank_weight', 0.8)
        kwargs.setdefault('dualview_neg_push_weight', 0.4)
        kwargs.setdefault('dualview_boundary_logit_weight', 1.05)
        kwargs.setdefault('dualview_view_agreement_weight', 0.07)
        kwargs.setdefault('dualview_loss_cap', 0.72)
        super().__init__(*args, **kwargs)
        self.dualview_boundary_tail_fraction = float(dualview_boundary_tail_fraction)
        self.dualview_boundary_tail_temperature = float(dualview_boundary_tail_temperature)
        self.dualview_boundary_support_margin = float(dualview_boundary_support_margin)
        self.dualview_boundary_agreement_floor = float(dualview_boundary_agreement_floor)
        self.dualview_boundary_tail_mix = float(dualview_boundary_tail_mix)
        self.dualview_boundary_allowed_logit = float(dualview_boundary_allowed_logit)
        self.dualview_boundary_allowed_from_anchor = bool(dualview_boundary_allowed_from_anchor)
        self.dualview_boundary_min_active_mean = float(dualview_boundary_min_active_mean)
        self.dualview_late_precision_start = float(dualview_late_precision_start)
        self.dualview_late_precision_width = float(max(dualview_late_precision_width, 1e-06))
        self.dualview_late_precision_boost = float(dualview_late_precision_boost)
        self.dualview_boundary_loss_boost = float(dualview_boundary_loss_boost)
        self.dualview_boundary_support_push_weight = float(dualview_boundary_support_push_weight)
        self.dualview_loss_cap = float(dualview_loss_cap)

class PULSELoss(_AdaptiveDualViewSupport):

    def __init__(self, *args, dualview_boundary_tail_fraction=0.12, dualview_boundary_tail_temperature=0.09, dualview_boundary_support_margin=0.08, dualview_boundary_agreement_floor=0.3, dualview_boundary_tail_mix=0.7, dualview_boundary_allowed_logit=0.0, dualview_boundary_allowed_from_anchor=False, dualview_boundary_min_active_mean=0.006, dualview_late_precision_start=0.42, dualview_late_precision_width=0.1, dualview_late_precision_boost=0.22, dualview_boundary_loss_boost=0.95, dualview_boundary_support_push_weight=0.16, dualview_loss_cap=0.58, dualview_recall_guard_enable=True, dualview_recall_guard_warmup=120, dualview_recall_guard_decay=0.997, dualview_recall_guard_logit_drop=0.22, dualview_recall_guard_support_drop=0.06, dualview_recall_guard_temperature=0.07, dualview_recall_guard_floor=0.22, dualview_recall_guard_hidden_protect=0.7, dualview_recall_guard_loss_weight=0.28, dualview_recall_guard_loss_cap=0.22, **kwargs):
        kwargs.setdefault('lambda_dualview', 0.105)
        kwargs.setdefault('dualview_warmup', 40)
        kwargs.setdefault('dualview_ramp', 120)
        kwargs.setdefault('dualview_num_pos_prototypes', 4)
        kwargs.setdefault('dualview_high_prob_threshold', 0.66)
        kwargs.setdefault('dualview_high_prob_temperature', 0.1)
        kwargs.setdefault('dualview_far_threshold', 0.4)
        kwargs.setdefault('dualview_close_threshold', 0.46)
        kwargs.setdefault('dualview_margin', 0.2)
        kwargs.setdefault('dualview_neg_rank_weight', 0.8)
        kwargs.setdefault('dualview_neg_push_weight', 0.4)
        kwargs.setdefault('dualview_boundary_logit_weight', 1.05)
        kwargs.setdefault('dualview_view_agreement_weight', 0.07)
        kwargs.setdefault('dualview_loss_cap', 0.58)
        super().__init__(*args, **kwargs)
        self.dualview_boundary_tail_fraction = float(dualview_boundary_tail_fraction)
        self.dualview_boundary_tail_temperature = float(dualview_boundary_tail_temperature)
        self.dualview_boundary_support_margin = float(dualview_boundary_support_margin)
        self.dualview_boundary_agreement_floor = float(dualview_boundary_agreement_floor)
        self.dualview_boundary_tail_mix = float(dualview_boundary_tail_mix)
        self.dualview_boundary_allowed_logit = float(dualview_boundary_allowed_logit)
        self.dualview_boundary_allowed_from_anchor = bool(dualview_boundary_allowed_from_anchor)
        self.dualview_boundary_min_active_mean = float(dualview_boundary_min_active_mean)
        self.dualview_late_precision_start = float(dualview_late_precision_start)
        self.dualview_late_precision_width = float(max(dualview_late_precision_width, 1e-06))
        self.dualview_late_precision_boost = float(dualview_late_precision_boost)
        self.dualview_boundary_loss_boost = float(dualview_boundary_loss_boost)
        self.dualview_boundary_support_push_weight = float(dualview_boundary_support_push_weight)
        self.dualview_loss_cap = float(dualview_loss_cap)
        self.dualview_recall_guard_enable = bool(dualview_recall_guard_enable)
        self.dualview_recall_guard_warmup = int(dualview_recall_guard_warmup)
        self.dualview_recall_guard_decay = float(dualview_recall_guard_decay)
        self.dualview_recall_guard_logit_drop = float(dualview_recall_guard_logit_drop)
        self.dualview_recall_guard_support_drop = float(dualview_recall_guard_support_drop)
        self.dualview_recall_guard_temperature = float(max(dualview_recall_guard_temperature, 1e-06))
        self.dualview_recall_guard_floor = float(min(max(dualview_recall_guard_floor, 0.0), 1.0))
        self.dualview_recall_guard_hidden_protect = float(min(max(dualview_recall_guard_hidden_protect, 0.0), 1.0))
        self.dualview_recall_guard_loss_weight = float(max(dualview_recall_guard_loss_weight, 0.0))
        self.dualview_recall_guard_loss_cap = float(max(dualview_recall_guard_loss_cap, 0.0))
        self._pos_logit_peak = None
        self._pos_support_peak = None

    def _top_tail_gate(self, values, fraction, temperature):
        flat = values.reshape(-1).detach()
        if flat.numel() == 0:
            return values.new_zeros(values.shape)
        frac = min(max(float(fraction), 1e-06), 1.0)
        k = max(1, int(math.ceil(frac * flat.numel())))
        tail_vals, _ = torch.topk(flat, k=k, largest=True, sorted=False)
        threshold = tail_vals.min()
        return torch.sigmoid((values.detach() - threshold) / max(float(temperature), 1e-06))

    def _late_precision_multiplier(self, ref):
        frac = float(self.current_epoch + 1) / float(max(1, self.max_iters))
        x = (frac - self.dualview_late_precision_start) / max(self.dualview_late_precision_width, 1e-06)
        boost = self.dualview_late_precision_boost * float(torch.sigmoid(ref.new_tensor(x)).detach().cpu().item())
        return ref.new_tensor(1.0 + max(0.0, boost))

    def _update_recall_peak(self, attr_name, current):
        cur = current.detach()
        prev = getattr(self, attr_name, None)
        if prev is None or getattr(prev, 'device', None) != cur.device:
            setattr(self, attr_name, cur)
            return cur
        decay = min(max(float(self.dualview_recall_guard_decay), 0.0), 0.99999)
        with torch.no_grad():
            updated = torch.maximum(prev.detach() * decay, cur)
        setattr(self, attr_name, updated.detach())
        return updated.detach()

    def _recall_guard(self, pos_anchor_logit, pos_edge_support, ref):
        if not self.dualview_recall_guard_enable:
            one = ref.new_tensor(1.0)
            zero = ref.new_tensor(0.0)
            return (one, zero, zero, zero)
        logit_peak = self._update_recall_peak('_pos_logit_peak', pos_anchor_logit)
        support_peak = self._update_recall_peak('_pos_support_peak', pos_edge_support)
        if self.current_epoch + 1 < self.dualview_recall_guard_warmup:
            one = ref.new_tensor(1.0)
            return (one, logit_peak, support_peak, ref.new_tensor(0.0))
        temp = max(self.dualview_recall_guard_temperature, 1e-06)
        logit_guard_raw = torch.sigmoid((pos_anchor_logit - (logit_peak - self.dualview_recall_guard_logit_drop)) / temp)
        support_guard_raw = torch.sigmoid((pos_edge_support - (support_peak - self.dualview_recall_guard_support_drop)) / temp)
        raw_guard = torch.minimum(logit_guard_raw, support_guard_raw)
        floor = ref.new_tensor(self.dualview_recall_guard_floor)
        guard = floor + (1.0 - floor) * raw_guard
        return (guard, logit_peak, support_peak, raw_guard)

    def _dualview_terms(self, pred_student, pred_teacher, positive_mask, unlabeled_mask, feat):
        main_feat, view_a, view_b = self._dualview_views(feat)
        if self.lambda_dualview <= 0.0 or main_feat is None or view_a is None or (view_b is None):
            return self._zero_dualview(pred_student)
        if view_a.shape[-2:] != view_b.shape[-2:]:
            return self._zero_dualview(pred_student)
        pos_mask = _ensure_4d_mask(positive_mask).to(pred_student.device)
        unl_mask = _ensure_4d_mask(unlabeled_mask).to(pred_student.device)
        pos_mask = self._resize_to_feat(pos_mask, view_a, mode='nearest') > 0.5
        unl_mask = self._resize_to_feat(unl_mask, view_a, mode='nearest') > 0.5
        student_logits = self._resize_to_feat(pred_student, view_a, mode='bilinear')
        teacher_logits = self._resize_to_feat(pred_teacher.detach(), view_a, mode='bilinear')
        pos_flat = pos_mask.reshape(-1)
        unl_flat = unl_mask.reshape(-1)
        if int(pos_flat.sum().item()) <= 3 or int(unl_flat.sum().item()) <= 3:
            return self._zero_dualview(pred_student)
        a_flat = self._normalise_rows(view_a.permute(0, 2, 3, 1).reshape(-1, view_a.shape[1]))
        b_flat = self._normalise_rows(view_b.permute(0, 2, 3, 1).reshape(-1, view_b.shape[1]))
        pos_a = a_flat[pos_flat]
        pos_b = b_flat[pos_flat]
        unl_a = a_flat[unl_flat]
        unl_b = b_flat[unl_flat]
        teacher_flat = teacher_logits.reshape(-1)
        student_flat = student_logits.reshape(-1)
        pos_teacher_logits = teacher_flat[pos_flat]
        pos_student_logits = student_flat[pos_flat]
        unl_teacher_logits = teacher_flat[unl_flat]
        unl_student_logits = student_flat[unl_flat]
        unl_prob = torch.sigmoid(unl_teacher_logits)
        unl_student_prob = torch.sigmoid(unl_student_logits.detach())
        agree_st = torch.exp(-torch.abs(unl_student_prob - unl_prob.detach()) / max(self.dualview_student_teacher_agree_temperature, 1e-06))
        proto_a_curr = self._proto_matrix(pos_a, pos_teacher_logits, self.dualview_num_pos_prototypes)
        proto_b_curr = self._proto_matrix(pos_b, pos_teacher_logits, self.dualview_num_pos_prototypes)
        with torch.no_grad():
            proto_a = self._update_proto_matrix('_dualview_pos_a', proto_a_curr)
            proto_b = self._update_proto_matrix('_dualview_pos_b', proto_b_curr)
        proto_a = proto_a.detach()
        proto_b = proto_b.detach()
        pos_support_a = self._support(pos_a, proto_a)
        pos_support_b = self._support(pos_b, proto_b)
        unl_support_a = self._support(unl_a, proto_a)
        unl_support_b = self._support(unl_b, proto_b)
        pos_support = 0.5 * (pos_support_a + pos_support_b)
        unl_support = 0.5 * (unl_support_a + unl_support_b)
        view_disagree = torch.abs(unl_support_a.detach() - unl_support_b.detach())
        view_agree = torch.exp(-view_disagree / max(self.dualview_sim_temperature, 1e-06))
        view_agree_boundary = torch.clamp(self.dualview_boundary_agreement_floor + (1.0 - self.dualview_boundary_agreement_floor) * view_agree, 0.0, 1.0)
        low_score = torch.sigmoid((self.dualview_low_prob_threshold - unl_prob.detach()) / max(self.dualview_low_prob_temperature, 1e-06))
        high_score = torch.sigmoid((unl_prob.detach() - self.dualview_high_prob_threshold) / max(self.dualview_high_prob_temperature, 1e-06))
        tail_gate = self._top_tail_gate(unl_prob, self.dualview_boundary_tail_fraction, self.dualview_boundary_tail_temperature)
        far_a = torch.sigmoid((self.dualview_far_threshold - unl_support_a.detach()) / max(self.dualview_sim_temperature, 1e-06))
        far_b = torch.sigmoid((self.dualview_far_threshold - unl_support_b.detach()) / max(self.dualview_sim_temperature, 1e-06))
        close_a = torch.sigmoid((unl_support_a.detach() - self.dualview_close_threshold) / max(self.dualview_sim_temperature, 1e-06))
        close_b = torch.sigmoid((unl_support_b.detach() - self.dualview_close_threshold) / max(self.dualview_sim_temperature, 1e-06))
        far_both = far_a * far_b
        close_both = torch.sqrt(torch.clamp(close_a * close_b, min=EPS))
        q_frac = min(max(float(self.dualview_pos_quantile), 1e-06), 1.0)
        k_pos_sim = max(1, int(math.ceil(q_frac * pos_support.numel())))
        k_pos_logit = max(1, int(math.ceil(q_frac * pos_teacher_logits.numel())))
        pos_edge_support = torch.topk(pos_support, k=k_pos_sim, largest=False, sorted=False).values.mean()
        pos_anchor_logit = torch.topk(pos_teacher_logits, k=k_pos_logit, largest=False, sorted=False).values.mean().detach()
        pos_student_anchor_logit = torch.topk(pos_student_logits, k=k_pos_logit, largest=False, sorted=False).values.mean()
        rel_far = torch.sigmoid((pos_edge_support.detach() - self.dualview_boundary_support_margin - unl_support.detach()) / max(self.dualview_sim_temperature, 1e-06))
        mixed_high = self.dualview_boundary_tail_mix * tail_gate + (1.0 - self.dualview_boundary_tail_mix) * high_score
        softened_far = torch.clamp(0.2 + 0.8 * far_both, 0.0, 1.0)
        neg_weight = (low_score * far_both * view_agree * agree_st).detach()
        recall_guard, recall_logit_peak, recall_support_peak, recall_guard_raw = self._recall_guard(pos_anchor_logit, pos_edge_support.detach(), pred_student)
        one_view_close = torch.maximum(close_a, close_b)
        hidden_protect = (high_score * one_view_close * agree_st).detach()
        protect_scale = torch.clamp(1.0 - self.dualview_recall_guard_hidden_protect * hidden_protect, min=0.18, max=1.0)
        boundary_weight = (mixed_high * rel_far * softened_far * view_agree_boundary * agree_st * protect_scale * recall_guard).detach()
        hidden_weight = (high_score * torch.maximum(close_both, one_view_close * 0.35) * agree_st).detach()
        neg_mean = neg_weight.mean()
        boundary_mean = boundary_weight.mean()
        hidden_mean = hidden_weight.mean()
        temp = max(self.dualview_temperature, 1e-06)
        neg_support = (neg_weight * unl_support).sum() / neg_weight.sum().clamp_min(EPS)
        neg_rank = F.softplus((self.dualview_margin + neg_support - pos_edge_support) / temp) * temp
        neg_push_each = F.softplus((unl_support - self.dualview_far_threshold) / temp) * temp
        neg_push = (neg_weight * neg_push_each).sum() / neg_weight.sum().clamp_min(EPS)
        pos_pull = torch.clamp(1.0 - pos_support, min=0.0).pow(2).mean()
        hidden_pull = (hidden_weight * torch.clamp(1.0 - unl_support, min=0.0).pow(2)).sum() / hidden_weight.sum().clamp_min(EPS)
        if self.dualview_boundary_allowed_from_anchor:
            allowed_logit = torch.minimum(pos_anchor_logit - self.dualview_margin, unl_student_logits.new_tensor(self.dualview_boundary_allowed_logit))
        else:
            allowed_logit = unl_student_logits.new_tensor(self.dualview_boundary_allowed_logit)
        boundary_each = F.softplus((unl_student_logits - allowed_logit) / temp) * temp
        boundary_logit = (boundary_weight * boundary_each).sum() / boundary_weight.sum().clamp_min(EPS)
        boundary_support_each = F.softplus((unl_support - (pos_edge_support.detach() - self.dualview_boundary_support_margin)) / temp) * temp
        boundary_support_push = (boundary_weight * boundary_support_each).sum() / boundary_weight.sum().clamp_min(EPS)
        view_agreement_loss = ((neg_weight + boundary_weight + hidden_weight) * view_disagree.pow(2)).sum() / (neg_weight + boundary_weight + hidden_weight).sum().clamp_min(EPS)
        boundary_top_logit = (boundary_weight * unl_student_logits.detach()).sum() / boundary_weight.sum().clamp_min(EPS)
        late_boost_base = self._late_precision_multiplier(pred_student)
        late_boost = 1.0 + (late_boost_base - 1.0) * recall_guard
        recall_guard_loss = pred_student.new_tensor(0.0)
        if self.current_epoch + 1 >= self.dualview_recall_guard_warmup:
            temp_rg = max(self.dualview_recall_guard_temperature, 1e-06)
            logit_retention = F.softplus((recall_logit_peak - self.dualview_recall_guard_logit_drop - pos_student_anchor_logit) / temp_rg) * temp_rg
            support_retention = F.softplus((recall_support_peak - self.dualview_recall_guard_support_drop - pos_edge_support) / temp_rg) * temp_rg
            recall_guard_loss = logit_retention + support_retention
            if self.dualview_recall_guard_loss_cap > 0:
                cap_rg = pred_student.new_tensor(self.dualview_recall_guard_loss_cap)
                recall_guard_loss = cap_rg * (1.0 - torch.exp(-recall_guard_loss / cap_rg))
        raw_loss = self.dualview_pos_pull_weight * pos_pull + self.dualview_hidden_pull_weight * hidden_pull + self.dualview_neg_rank_weight * neg_rank + self.dualview_neg_push_weight * neg_push + late_boost * self.dualview_boundary_loss_boost * self.dualview_boundary_logit_weight * boundary_logit + late_boost * self.dualview_boundary_support_push_weight * boundary_support_push + self.dualview_recall_guard_loss_weight * recall_guard_loss + self.dualview_view_agreement_weight * view_agreement_loss
        cap = self.dualview_loss_cap if self.dualview_loss_cap > 0 else self.dualview_loss_cap
        if cap > 0:
            raw_loss = cap * (1.0 - torch.exp(-raw_loss / cap))
        active_signal = torch.maximum(neg_mean / max(self.dualview_min_neg_weight, 1e-06), boundary_mean / max(self.dualview_boundary_min_active_mean, 1e-06))
        active = self._dualview_warm_gate(pred_student) * torch.clamp(active_signal, 0.0, max(self.dualview_max_active, 0.0))
        dualview_loss = active * raw_loss
        return {'dualview_loss': dualview_loss, 'dualview_active': active.detach(), 'dualview_pos_pull': pos_pull.detach(), 'dualview_hidden_pull': hidden_pull.detach(), 'dualview_neg_rank': neg_rank.detach(), 'dualview_neg_push': neg_push.detach(), 'dualview_boundary_logit': boundary_logit.detach(), 'dualview_view_agreement': view_agreement_loss.detach(), 'dualview_neg_weight_mean': neg_mean.detach(), 'dualview_boundary_weight_mean': boundary_mean.detach(), 'dualview_hidden_weight_mean': hidden_mean.detach(), 'dualview_pos_support_mean': pos_support.mean().detach(), 'dualview_unl_support_mean': unl_support.mean().detach(), 'dualview_view_disagreement_mean': view_disagree.mean().detach(), 'dualview_pos_anchor_logit': pos_anchor_logit.detach(), 'dualview_boundary_top_logit': boundary_top_logit.detach(), 'dualview_tail_gate_mean': tail_gate.mean().detach(), 'dualview_relative_far_mean': rel_far.mean().detach(), 'dualview_allowed_logit': allowed_logit.detach(), 'dualview_late_boost': late_boost.detach(), 'dualview_recall_guard': recall_guard.detach(), 'dualview_recall_guard_raw': recall_guard_raw.detach(), 'dualview_recall_logit_peak': recall_logit_peak.detach(), 'dualview_recall_support_peak': recall_support_peak.detach(), 'dualview_hidden_protect_mean': hidden_protect.mean().detach(), 'dualview_recall_guard_loss': recall_guard_loss.detach()}

def build_loss_function(cfg):
    if cfg.get('type') != 'PULSELoss':
        raise KeyError(f"Unknown loss type: {cfg.get('type')}")
    return PULSELoss(**cfg['params'])
