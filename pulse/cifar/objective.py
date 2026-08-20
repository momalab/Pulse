import math
from typing import Dict
import torch
import torch.nn.functional as F
EPS = 1e-08

def bernoulli_symmetric_kl(student_prob: torch.Tensor, teacher_prob: torch.Tensor) -> torch.Tensor:
    p_s = torch.stack([1.0 - student_prob, student_prob], dim=1).clamp(EPS, 1.0 - EPS)
    p_t = torch.stack([1.0 - teacher_prob, teacher_prob], dim=1).clamp(EPS, 1.0 - EPS)
    kl_ts = (p_t * (p_t.log() - p_s.log())).sum(dim=1)
    kl_st = (p_s * (p_s.log() - p_t.log())).sum(dim=1)
    return kl_ts + kl_st

class TeacherStudentConsistency:

    def __init__(self, teacher_temperature: float=0.7, confidence_threshold: float=0.75, low_confidence_weight: float=0.1):
        self.teacher_temperature = float(teacher_temperature)
        self.confidence_threshold = float(confidence_threshold)
        self.low_confidence_weight = float(low_confidence_weight)

    def __call__(self, logits_s: torch.Tensor, logits_t: torch.Tensor, pos_mask: torch.Tensor, unl_mask: torch.Tensor) -> torch.Tensor:
        prob_s = torch.sigmoid(logits_s)
        sharp_t = torch.sigmoid(logits_t.detach() / max(self.teacher_temperature, EPS))
        per_sample = bernoulli_symmetric_kl(prob_s, sharp_t)
        conf = torch.maximum(sharp_t, 1.0 - sharp_t)
        weights = torch.zeros_like(conf)
        weights[pos_mask] = 1.0
        unl_conf = conf[unl_mask]
        if unl_conf.numel() > 0:
            weights[unl_mask] = torch.where(unl_conf >= self.confidence_threshold, 1.0, self.low_confidence_weight)
        denom = weights.sum().clamp_min(1.0)
        return (per_sample * weights).sum() / denom

class PULSELoss:

    def __init__(self, lambda_pos: float=1.0, lambda_unl: float=0.25, lambda_hn: float=0.85, lambda_top: float=0.75, lambda_spread: float=0.25, lambda_qcov: float=0.35, lambda_compact: float=0.006, lambda_hidden: float=0.08, lambda_boundary: float=0.55, num_proto: int=4, q_tail: float=0.2, coverage_margin: float=0.04, coverage_min: float=0.62, coverage_max: float=0.86, qcov_temperature: float=0.06, hard_negative_margin_logit: float=0.1, hard_lse_alpha: float=8.0, hard_rank_temperature: float=0.12, teacher_negative_quantile: float=0.25, teacher_negative_temperature: float=0.08, far_distance_threshold: float=0.42, far_distance_temperature: float=0.1, high_score_threshold: float=0.6, high_score_temperature: float=0.08, hidden_score_threshold: float=0.72, hidden_score_temperature: float=0.08, agreement_temperature: float=0.12, top_tail_quantile: float=0.9, top_tail_target: float=0.78, top_tail_temperature: float=0.06, spread_low_quantile: float=0.1, spread_high_quantile: float=0.9, spread_min: float=0.16, spread_temperature: float=0.06, peak_decay: float=0.995, allowed_tail_drop: float=0.05, recall_temperature: float=0.04, boundary_min_scale: float=0.35, unl_min_scale: float=0.25, cap: float=8.0):
        self.lambda_pos = float(lambda_pos)
        self.lambda_unl = float(lambda_unl)
        self.lambda_hn = float(lambda_hn)
        self.lambda_top = float(lambda_top)
        self.lambda_spread = float(lambda_spread)
        self.lambda_qcov = float(lambda_qcov)
        self.lambda_compact = float(lambda_compact)
        self.lambda_hidden = float(lambda_hidden)
        self.lambda_boundary = float(lambda_boundary)
        self.num_proto = int(num_proto)
        self.q_tail = float(q_tail)
        self.coverage_margin = float(coverage_margin)
        self.coverage_min = float(coverage_min)
        self.coverage_max = float(coverage_max)
        self.qcov_temperature = float(qcov_temperature)
        self.hard_negative_margin_logit = float(hard_negative_margin_logit)
        self.hard_lse_alpha = float(hard_lse_alpha)
        self.hard_rank_temperature = float(hard_rank_temperature)
        self.teacher_negative_quantile = float(teacher_negative_quantile)
        self.teacher_negative_temperature = float(teacher_negative_temperature)
        self.far_distance_threshold = float(far_distance_threshold)
        self.far_distance_temperature = float(far_distance_temperature)
        self.high_score_threshold = float(high_score_threshold)
        self.high_score_temperature = float(high_score_temperature)
        self.hidden_score_threshold = float(hidden_score_threshold)
        self.hidden_score_temperature = float(hidden_score_temperature)
        self.agreement_temperature = float(agreement_temperature)
        self.top_tail_quantile = float(top_tail_quantile)
        self.top_tail_target = float(top_tail_target)
        self.top_tail_temperature = float(top_tail_temperature)
        self.spread_low_quantile = float(spread_low_quantile)
        self.spread_high_quantile = float(spread_high_quantile)
        self.spread_min = float(spread_min)
        self.spread_temperature = float(spread_temperature)
        self.peak_decay = float(peak_decay)
        self.allowed_tail_drop = float(allowed_tail_drop)
        self.recall_temperature = float(recall_temperature)
        self.boundary_min_scale = float(boundary_min_scale)
        self.unl_min_scale = float(unl_min_scale)
        self.cap = float(cap)
        self.qtail_peak = None

    @staticmethod
    def _quantile(values: torch.Tensor, q: float) -> torch.Tensor:
        if values.numel() == 0:
            return values.new_tensor(0.0)
        return torch.quantile(values.float(), min(max(float(q), 0.0), 1.0))

    @staticmethod
    def _saturating_cap(value: torch.Tensor, cap: float) -> torch.Tensor:
        cap = max(float(cap), EPS)
        return value.new_tensor(cap) * (1.0 - torch.exp(-value / cap))

    def _update_qtail_peak(self, qtail: torch.Tensor) -> torch.Tensor:
        q_det = qtail.detach()
        if self.qtail_peak is None:
            self.qtail_peak = q_det.clone()
        else:
            self.qtail_peak = torch.maximum(self.qtail_peak.to(qtail.device) * self.peak_decay, q_det)
        return self.qtail_peak.to(qtail.device)

    def _positive_prototypes(self, pos_feat: torch.Tensor, pos_scores_t: torch.Tensor) -> torch.Tensor:
        k = max(1, min(self.num_proto, pos_feat.shape[0]))
        order = torch.argsort(pos_scores_t.detach())
        chunks = torch.chunk(order, k)
        protos = []
        for ch in chunks:
            if ch.numel() > 0:
                protos.append(pos_feat[ch].mean(dim=0, keepdim=True))
        return F.normalize(torch.cat(protos, dim=0), dim=1)

    def __call__(self, logits_s: torch.Tensor, logits_t: torch.Tensor, pos_mask: torch.Tensor, unl_mask: torch.Tensor, feat: torch.Tensor) -> Dict[str, torch.Tensor]:
        scores_s = torch.sigmoid(logits_s)
        scores_t = torch.sigmoid(logits_t.detach())
        pos_scores = scores_s[pos_mask]
        unl_scores = scores_s[unl_mask]
        pos_scores_t = scores_t[pos_mask]
        unl_scores_t = scores_t[unl_mask]
        pos_logits_s = logits_s[pos_mask]
        unl_logits_s = logits_s[unl_mask]
        pos_feat = feat[pos_mask]
        unl_feat = feat[unl_mask]
        if pos_scores.numel() == 0 or unl_scores.numel() == 0:
            raise RuntimeError('RGBPulseCIFARBoundaryLoss requires at least one positive and one unlabeled sample per batch.')
        p_bce = -torch.log(pos_scores.clamp_min(EPS)).mean()
        unl_mean = unl_scores.mean()
        if pos_feat.shape[0] <= 1:
            compact = feat.new_tensor(0.0)
            pos_sim_unl = unl_scores.new_zeros(unl_scores.shape)
            pos_sim_pos = pos_scores.new_ones(pos_scores.shape)
        else:
            protos = self._positive_prototypes(pos_feat, pos_scores_t)
            pos_n = F.normalize(pos_feat, dim=1)
            unl_n = F.normalize(unl_feat, dim=1)
            pos_sim_pos = pos_n.matmul(protos.t()).max(dim=1).values
            pos_sim_unl = unl_n.matmul(protos.t()).max(dim=1).values
            compact = (1.0 - pos_sim_pos).pow(2).mean()
        pos_distance_unl = 1.0 - pos_sim_unl
        far_weight = torch.sigmoid((pos_distance_unl - self.far_distance_threshold) / max(self.far_distance_temperature, EPS))
        k_pos = max(1, int(math.ceil(self.q_tail * pos_scores.numel())))
        weak_idx = torch.topk(pos_scores_t.detach(), k=k_pos, largest=False, sorted=False).indices
        weak_pos_scores = pos_scores[weak_idx]
        weak_pos_logits = pos_logits_s[weak_idx]
        qtail = weak_pos_scores.mean()
        teacher_qtail = pos_scores_t[weak_idx].mean().detach()
        qtail_peak = self._update_qtail_peak(qtail)
        coverage_target = torch.clamp(teacher_qtail + pos_scores.new_tensor(self.coverage_margin), min=self.coverage_min, max=self.coverage_max)
        qcov_pen = F.softplus((coverage_target - qtail) / max(self.qcov_temperature, EPS)) * self.qcov_temperature
        recall_gate = torch.sigmoid((qtail.detach() - (qtail_peak.detach() - self.allowed_tail_drop)) / max(self.recall_temperature, EPS))
        unl_scale = pos_scores.new_tensor(self.unl_min_scale) + (1.0 - self.unl_min_scale) * recall_gate
        boundary_scale = pos_scores.new_tensor(self.boundary_min_scale) + (1.0 - self.boundary_min_scale) * recall_gate
        agreement = torch.exp(-torch.abs(unl_scores.detach() - unl_scores_t.detach()) / max(self.agreement_temperature, EPS))
        high_weight = torch.sigmoid((unl_scores.detach() - self.high_score_threshold) / max(self.high_score_temperature, EPS))
        hidden_weight = torch.sigmoid((unl_scores_t.detach() - self.hidden_score_threshold) / max(self.hidden_score_temperature, EPS)) * (1.0 - far_weight.detach()) * agreement
        neg_q = self._quantile(unl_scores_t.detach(), self.teacher_negative_quantile)
        teacher_neg_weight = torch.sigmoid((neg_q - unl_scores_t) / max(self.teacher_negative_temperature, EPS))
        neg_like_weight = torch.clamp(teacher_neg_weight + high_weight * far_weight.detach() * agreement, 0.0, 1.0)
        alpha = max(self.hard_lse_alpha, EPS)
        weighted_exp = neg_like_weight * torch.exp(alpha * unl_logits_s)
        neg_ref = (torch.log(weighted_exp.sum() + EPS) - torch.log(neg_like_weight.sum() + EPS)) / alpha
        rank_temp = max(self.hard_rank_temperature, EPS)
        hnr = neg_like_weight.mean() * (F.softplus((self.hard_negative_margin_logit + neg_ref - weak_pos_logits) / rank_temp) * rank_temp).mean()
        weak_anchor = weak_pos_logits.mean().detach()
        boundary_residual = (high_weight * far_weight.detach() * agreement * F.relu(unl_logits_s - weak_anchor + self.hard_negative_margin_logit).pow(2)).mean()
        hidden_pull = (hidden_weight * pos_distance_unl).mean()
        top_q = self._quantile(unl_scores, self.top_tail_quantile)
        top_pen = F.softplus((top_q - unl_scores.new_tensor(self.top_tail_target)) / max(self.top_tail_temperature, EPS)) * self.top_tail_temperature
        lo_q = self._quantile(unl_scores, self.spread_low_quantile)
        hi_q = self._quantile(unl_scores, self.spread_high_quantile)
        spread = (hi_q - lo_q).clamp_min(0.0)
        spread_pen = F.softplus((unl_scores.new_tensor(self.spread_min) - spread) / max(self.spread_temperature, EPS)) * self.spread_temperature
        raw_total = self.lambda_pos * p_bce + self.lambda_unl * unl_scale * unl_mean + self.lambda_hn * hnr + self.lambda_top * top_pen + self.lambda_spread * spread_pen + self.lambda_qcov * qcov_pen + self.lambda_compact * compact + self.lambda_hidden * hidden_pull + self.lambda_boundary * boundary_scale * boundary_residual
        total = self._saturating_cap(raw_total, self.cap)
        return {'loss': total, 'raw_loss_uncapped': raw_total.detach(), 'p_bce': p_bce.detach(), 'unl_mean': unl_mean.detach(), 'unl_scale': unl_scale.detach(), 'compact': compact.detach(), 'hn_excess': hnr.detach(), 'hard_weight_mean': neg_like_weight.mean().detach(), 'teacher_neg_weight_mean': teacher_neg_weight.mean().detach(), 'boundary_residual': boundary_residual.detach(), 'boundary_scale': boundary_scale.detach(), 'hidden_pull': hidden_pull.detach(), 'hidden_weight_mean': hidden_weight.mean().detach(), 'qcov_pen': qcov_pen.detach(), 'qtail': qtail.detach(), 'qtail_peak': qtail_peak.detach(), 'coverage_target': coverage_target.detach(), 'pos_mean': pos_scores.mean().detach(), 'neg_teacher_q': neg_q.detach(), 'neg_ref': neg_ref.detach(), 'top_tail': top_q.detach(), 'top_pen': top_pen.detach(), 'spread': spread.detach(), 'spread_pen': spread_pen.detach(), 'far_weight_mean': far_weight.mean().detach(), 'agreement_mean': agreement.mean().detach()}
