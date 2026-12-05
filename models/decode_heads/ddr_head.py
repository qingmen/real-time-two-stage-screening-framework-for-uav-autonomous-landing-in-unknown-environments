# Copyright (c) OpenMMLab. All rights reserved.
from typing import Tuple, Union
import math
import torch
import torch.nn as nn
from mmcv.cnn import ConvModule, build_activation_layer, build_norm_layer
from torch import Tensor

from mmseg.models.decode_heads.decode_head import BaseDecodeHead
from mmseg.models.losses import accuracy
from mmseg.models.utils import resize
from mmseg.registry import MODELS
from mmseg.utils import OptConfigType, SampleList
import torch.nn.functional as F

@MODELS.register_module()
class DDRHead(BaseDecodeHead):
    """Decode head for DDRNet-Landing.

    Besides the standard dual-branch segmentation head, this head integrates
    a parameter-free Boundary Optimization Module (BOM). It derives boundary
    confidence from segmentation entropy and applies a boundary focal loss.

    Args:
        in_channels (int): Number of input channels.
        channels (int): Number of output channels.
        num_classes (int): Number of classes.
        norm_cfg (dict, optional): Config dict for normalization layer.
            Default: dict(type='BN').
        act_cfg (dict, optional): Config dict for activation layer.
            Default: dict(type='ReLU', inplace=True).
        use_bom (bool): Whether to enable the Boundary Optimization Module
            (BOM). Default: False.
        edge_loss_weight (float): Weight for the boundary loss. Default: 1.0.
        edge_width (int): Width for boundary dilation. Default: 5.
    """

    def __init__(self,
                 in_channels: int,
                 channels: int,
                 num_classes: int,
                 norm_cfg: OptConfigType = dict(type='BN'),
                 act_cfg: OptConfigType = dict(type='ReLU', inplace=True),
                 use_bom: bool = False,
                 edge_loss_weight: float = 1.0,
                 edge_width: int = 5,
                 gamma: float = 2.0,
                 alpha: float = 0.25,
                 **kwargs):
        super().__init__(
            in_channels,
            channels,
            num_classes=num_classes,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
            **kwargs)

        self.head = self._make_base_head(self.in_channels, self.channels)
        self.aux_head = self._make_base_head(self.in_channels // 2,
                                             self.channels)
        self.aux_cls_seg = nn.Conv2d(
            self.channels, self.out_channels, kernel_size=1)

        self.use_bom = use_bom
        self.edge_width = edge_width
        self.edge_loss_weight = edge_loss_weight
        self.gamma = gamma
        self.alpha = alpha

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(
            self,
            inputs: Union[Tensor,
                          Tuple[Tensor]]) -> Union[Tensor, Tuple[Tensor]]:
        if self.training:
            c3_feat, c5_feat = inputs
            x_c = self.head(c5_feat)
            x_c = self.cls_seg(x_c)
            x_s = self.aux_head(c3_feat)
            x_s = self.aux_cls_seg(x_s)

            return x_c, x_s
        else:
            x_c = self.head(inputs)
            x_c = self.cls_seg(x_c)
            return x_c

    def _make_base_head(self, in_channels: int,
                        channels: int) -> nn.Sequential:
        layers = [
            ConvModule(
                in_channels,
                channels,
                kernel_size=3,
                padding=1,
                norm_cfg=self.norm_cfg,
                act_cfg=self.act_cfg,
                order=('norm', 'act', 'conv')),
            build_norm_layer(self.norm_cfg, channels)[1],
            build_activation_layer(self.act_cfg),
        ]

        return nn.Sequential(*layers)

    def loss_by_feat(self, seg_logits: Tuple[Tensor, ...],
                     batch_data_samples: SampleList) -> dict:
        loss = dict()
        context_logit, spatial_logit = seg_logits[:2]
        seg_label = self._stack_batch_gt(batch_data_samples)
        target_size = seg_label.shape[2:]

        context_logit = resize(
            context_logit,
            size=target_size,
            mode='bilinear',
            align_corners=self.align_corners)
        spatial_logit = resize(
            spatial_logit,
            size=target_size,
            mode='bilinear',
            align_corners=self.align_corners)
        seg_label = seg_label.squeeze(1)

        loss['loss_context'] = self.loss_decode[0](context_logit, seg_label)
        loss['loss_context'] += context_logit.sum() * 0.0
        loss['loss_spatial'] = self.loss_decode[1](spatial_logit, seg_label)
        loss['acc_seg'] = accuracy(
            context_logit, seg_label, ignore_index=self.ignore_index)

        # Edge loss computation
        if self.use_bom:
            gt_edge_map = self.generate_boundary_map(
                seg_label,
                ignore_index=self.ignore_index,
                edge_width=self.edge_width)
            loss['loss_boundary_context'] = self.compute_boundary_loss(
                context_logit, seg_label, gt_edge_map)
            loss['loss_boundary_spatial'] = self.compute_boundary_loss(
                spatial_logit, seg_label, gt_edge_map)

            with torch.no_grad():
                valid_pixels = (seg_label != self.ignore_index).sum()
                edge_pixels = gt_edge_map.sum()
                if valid_pixels > 0:
                    loss['edge_ratio'] = edge_pixels.float() / valid_pixels.float()
                else:
                    loss['edge_ratio'] = torch.tensor(0.0, device=seg_label.device)

        return loss

    def generate_boundary_map(self, seg_map: torch.Tensor,
                             ignore_index: int = 255,
                             edge_width: int = 3) -> torch.Tensor:
        if seg_map.dim() == 2:
            seg_map = seg_map.unsqueeze(0)


        valid_mask = (seg_map != ignore_index)

        edge = self._generate_boundary_diff(seg_map, valid_mask)

        if edge_width > 1:
            edge = self.dilate_tensor(edge.float(), edge_width).to(torch.uint8)
        border_egde_width = edge_width + 1
        edge[:, :border_egde_width, :] = 0
        edge[:, -border_egde_width:, :] = 0
        edge[:, :, :border_egde_width] = 0
        edge[:, :, -border_egde_width:] = 0
        return edge

    def _generate_boundary_diff(self, seg_map: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        B, H, W = seg_map.shape

        # 创建边缘map
        edge = torch.zeros_like(seg_map, dtype=torch.uint8)

        # 8个方向的偏移 (dy, dx)
        directions = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

        for dy, dx in directions:
            # 计算偏移后的坐标范围
            y_start = max(0, -dy)
            y_end = min(H, H - dy)
            x_start = max(0, -dx)
            x_end = min(W, W - dx)

            current = seg_map[:, y_start:y_end, x_start:x_end]
            neighbor = seg_map[:, y_start+dy:y_end+dy, x_start+dx:x_end+dx]
            valid_current = valid_mask[:, y_start:y_end, x_start:x_end]
            valid_neighbor = valid_mask[:, y_start+dy:y_end+dy, x_start+dx:x_end+dx]

            diff_mask = (current != neighbor) & valid_current & valid_neighbor
            edge[:, y_start:y_end, x_start:x_end] |= diff_mask.to(torch.uint8)

        return edge


    def dilate_tensor(self, tensor: torch.Tensor, kernel_size: int) -> torch.Tensor:
        B, H, W = tensor.shape

        # Add channel dimension for conv2d: (B, 1, H, W)
        tensor = tensor.unsqueeze(1)

        # Use max_pool2d with same padding to achieve dilation effect
        padding = kernel_size // 2
        dilated = F.max_pool2d(
            tensor,
            kernel_size=kernel_size,
            stride=1,
            padding=padding
        )

        # Remove channel dimension: (B, H, W)
        return dilated.squeeze(1)

    def compute_boundary_loss(self,
                          seg_logits: torch.Tensor,
                          target_labels: torch.Tensor,
                          gt_edge_map: torch.Tensor = None) -> torch.Tensor:
        if gt_edge_map is None:
            gt_edge_map = self.generate_boundary_map(
                target_labels, self.ignore_index, self.edge_width)
        gt_edge = gt_edge_map.to(dtype=seg_logits.dtype)
        valid_mask = (target_labels != self.ignore_index).float()

        class_probabilities = torch.softmax(seg_logits, dim=1)
        entropy = -(class_probabilities * torch.log_softmax(
            seg_logits, dim=1)).sum(dim=1)
        p = (entropy / math.log(seg_logits.shape[1])).clamp(
            min=1e-6, max=1 - 1e-6)

        bce_loss = F.binary_cross_entropy(p, gt_edge, reduction='none')
        pt = p * gt_edge + (1 - p) * (1 - gt_edge)

        alpha_t = self.alpha * gt_edge + (1 - self.alpha) * (1 - gt_edge)
        focal_loss = alpha_t * torch.pow(1 - pt, self.gamma) * bce_loss
        focal_loss = focal_loss * valid_mask
        focal_loss = focal_loss.sum() / valid_mask.sum().clamp_min(1.0)
        return focal_loss * self.edge_loss_weight
