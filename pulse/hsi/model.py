import torch
import torch.nn as nn
import torch.nn.functional as F

class BasicConv(nn.Module):

    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1, groups=1, relu=True, bias=False):
        super().__init__()
        self.out_channels = out_planes
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        self.relu = nn.ReLU() if relu else None

    def forward(self, x):
        x = self.conv(x)
        if self.relu is not None:
            x = self.relu(x)
        return x

class Flatten(nn.Module):

    def forward(self, x):
        return x.view(x.size(0), -1)

class ChannelGate(nn.Module):

    def __init__(self, gate_channels, reduction_ratio=16, pool_types=None):
        super().__init__()
        pool_types = pool_types or ['avg', 'max']
        self.gate_channels = gate_channels
        self.mlp = nn.Sequential(Flatten(), nn.Linear(gate_channels, gate_channels // reduction_ratio), nn.ReLU(), nn.Linear(gate_channels // reduction_ratio, gate_channels))
        self.pool_types = pool_types

    def forward(self, x):
        channel_att_sum = None
        for pool_type in self.pool_types:
            if pool_type == 'avg':
                pool = F.avg_pool2d(x, (x.size(2), x.size(3)), stride=(x.size(2), x.size(3)))
            elif pool_type == 'max':
                pool = F.max_pool2d(x, (x.size(2), x.size(3)), stride=(x.size(2), x.size(3)))
            else:
                raise ValueError(f'Unsupported pool type: {pool_type}')
            channel_att_raw = self.mlp(pool)
            channel_att_sum = channel_att_raw if channel_att_sum is None else channel_att_sum + channel_att_raw
        scale = torch.sigmoid(channel_att_sum).unsqueeze(2).unsqueeze(3).expand_as(x)
        return x * scale

class ChannelPool(nn.Module):

    def forward(self, x):
        return torch.cat((torch.max(x, 1)[0].unsqueeze(1), torch.mean(x, 1).unsqueeze(1)), dim=1)

class SpatialGate(nn.Module):

    def __init__(self):
        super().__init__()
        kernel_size = 7
        self.compress = ChannelPool()
        self.spatial = BasicConv(2, 1, kernel_size, stride=1, padding=(kernel_size - 1) // 2, relu=False)

    def forward(self, x):
        x_compress = self.compress(x)
        x_out = self.spatial(x_compress)
        scale = torch.sigmoid(x_out)
        return x * scale

class CBAM(nn.Module):

    def __init__(self, gate_channels, reduction_ratio=16, pool_types=None):
        super().__init__()
        self.channel_gate = ChannelGate(gate_channels, reduction_ratio, pool_types)
        self.spatial_gate = SpatialGate()

    def forward(self, x):
        x = self.channel_gate(x)
        x = self.spatial_gate(x)
        return x

def conv3x3_gn_relu(in_channel, out_channel, num_group):
    return nn.Sequential(nn.Conv2d(in_channel, out_channel, 3, 1, 1), nn.GroupNorm(num_group, out_channel), nn.ReLU(inplace=True))

def downsample2x(in_channel, out_channel):
    return nn.Sequential(nn.Conv2d(in_channel, out_channel, 3, 2, 1), nn.ReLU(inplace=True))

def repeat_block(block_channel, r, n):
    layers = [nn.Sequential(CBAM(block_channel), conv3x3_gn_relu(block_channel, block_channel, r)) for _ in range(n)]
    return nn.Sequential(*layers)

class FreeOCNet(nn.Module):

    def __init__(self, in_channels, num_classes, block_channels, num_blocks, inner_dim, reduction_ratio, refined_head=False, head_hidden_ratio=1.0, boundary_projection_dim=0, boundary_projection_hidden_ratio=0.5, dual_view_projection_dim=0, dual_view_projection_hidden_ratio=0.5):
        super().__init__()
        r = int(16 * reduction_ratio)
        block1_channels = int(block_channels[0] * reduction_ratio / r) * r
        block2_channels = int(block_channels[1] * reduction_ratio / r) * r
        block3_channels = int(block_channels[2] * reduction_ratio / r) * r
        block4_channels = int(block_channels[3] * reduction_ratio / r) * r
        self.feature_ops = nn.ModuleList([conv3x3_gn_relu(in_channels, block1_channels, r), repeat_block(block1_channels, r, num_blocks[0]), nn.Identity(), downsample2x(block1_channels, block2_channels), repeat_block(block2_channels, r, num_blocks[1]), nn.Identity(), downsample2x(block2_channels, block3_channels), repeat_block(block3_channels, r, num_blocks[2]), nn.Identity(), downsample2x(block3_channels, block4_channels), repeat_block(block4_channels, r, num_blocks[3]), nn.Identity()])
        inner_dim = int(inner_dim * reduction_ratio)
        self.reduce_1x1convs = nn.ModuleList([nn.Conv2d(block1_channels, inner_dim, 1), nn.Conv2d(block2_channels, inner_dim, 1), nn.Conv2d(block3_channels, inner_dim, 1), nn.Conv2d(block4_channels, inner_dim, 1)])
        self.fuse_3x3convs = nn.ModuleList([nn.Conv2d(inner_dim, inner_dim, 3, 1, 1), nn.Conv2d(inner_dim, inner_dim, 3, 1, 1), nn.Conv2d(inner_dim, inner_dim, 3, 1, 1), nn.Conv2d(inner_dim, inner_dim, 3, 1, 1)])
        self.cls_pred_conv = nn.Conv2d(inner_dim, num_classes, 1)
        self.refined_head = bool(refined_head)
        if self.refined_head:
            head_hidden = max(r, int(inner_dim * float(head_hidden_ratio) / r) * r)
            self.refine_conv = conv3x3_gn_relu(inner_dim, head_hidden, r)
            self.refine_pred_conv = nn.Conv2d(head_hidden, num_classes, 1)
        self.boundary_projection_dim = int(boundary_projection_dim or 0)
        if self.boundary_projection_dim > 0:
            hidden_raw = max(1, int(inner_dim * float(boundary_projection_hidden_ratio)))
            hidden = max(r, int(max(hidden_raw, r) / r) * r)
            self.boundary_projection = nn.Sequential(nn.Conv2d(inner_dim, hidden, 1), nn.GroupNorm(1, hidden), nn.ReLU(inplace=True), nn.Conv2d(hidden, self.boundary_projection_dim, 1))
        else:
            self.boundary_projection = None
        self.dual_view_projection_dim = int(dual_view_projection_dim or 0)
        if self.dual_view_projection_dim > 0:
            hidden_raw = max(1, int(inner_dim * float(dual_view_projection_hidden_ratio)))
            hidden = max(r, int(max(hidden_raw, r) / r) * r)
            self.dual_view_spectral_projection = nn.Sequential(nn.Conv2d(inner_dim, hidden, 1), nn.GroupNorm(1, hidden), nn.ReLU(inplace=True), nn.Conv2d(hidden, self.dual_view_projection_dim, 1))
            self.dual_view_spatial_projection = nn.Sequential(nn.Conv2d(inner_dim, hidden, 3, 1, 1), nn.GroupNorm(1, hidden), nn.ReLU(inplace=True), nn.Conv2d(hidden, self.dual_view_projection_dim, 1))
        else:
            self.dual_view_spectral_projection = None
            self.dual_view_spatial_projection = None

    def top_down(self, top, lateral):
        top2x = F.interpolate(top, scale_factor=2.0, mode='nearest')
        return lateral + top2x

    def forward(self, x, y=None, w=None, return_feat=False, **kwargs):
        feat_list = []
        for op in self.feature_ops:
            x = op(x)
            if isinstance(op, nn.Identity):
                feat_list.append(x)
        inner_feat_list = [self.reduce_1x1convs[i](feat) for i, feat in enumerate(feat_list)]
        inner_feat_list.reverse()
        out_feat_list = [self.fuse_3x3convs[0](inner_feat_list[0])]
        for i in range(len(inner_feat_list) - 1):
            inner = self.top_down(out_feat_list[i], inner_feat_list[i + 1])
            out = self.fuse_3x3convs[i + 1](inner)
            out_feat_list.append(out)
        final_feat = out_feat_list[-1]
        logit = self.cls_pred_conv(final_feat)
        if self.refined_head:
            refined_feat = self.refine_conv(final_feat)
            logit = logit + self.refine_pred_conv(refined_feat)
        if return_feat:
            aux_feat = self.boundary_projection(final_feat) if self.boundary_projection is not None else final_feat
            if self.dual_view_spectral_projection is not None and self.dual_view_spatial_projection is not None:
                feat_dict = {'main': aux_feat, 'spectral': self.dual_view_spectral_projection(final_feat), 'spatial': self.dual_view_spatial_projection(final_feat)}
                return (logit, feat_dict)
            return (logit, aux_feat)
        return logit

def build_model(cfg):
    if cfg.get('type') != 'FreeOCNet':
        raise KeyError(f"Unknown model type: {cfg.get('type')}")
    return FreeOCNet(**cfg['params'])
