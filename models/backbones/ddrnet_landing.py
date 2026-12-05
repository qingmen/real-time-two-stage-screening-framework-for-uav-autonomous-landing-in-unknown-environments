# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn
from mmengine.model import BaseModule
import numpy as np
from mmseg.models.utils import DAPPM,  resize
from mmseg.registry import MODELS
from mmseg.utils import OptConfigType

TH_CHANNEL = 128


class Conv(nn.Module):
    default_act = nn.SiLU()

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """Initialize Conv layer with given arguments including activation."""
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, p or k // 2,
                              groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2, momentum=0.1)
        self.act = self.default_act if act is True else act if isinstance(
            act, nn.Module) else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class FastDAPPM(nn.Module):
    def __init__(self, inplanes, branch_planes, outplanes):
        super(FastDAPPM, self).__init__()
        self.pool = nn.MaxPool2d(kernel_size=5, stride=1, padding=2)
        self.cv1 = Conv(inplanes, branch_planes, k=1)
        self.cvs = nn.ModuleList(
            [Conv(branch_planes, branch_planes, k=3, s=1) for _ in range(4)])
        self.cv2 = Conv(branch_planes * 5, outplanes, k=1)

    def forward(self, x):
        y = self.cv1(x)
        features = [y]
        for conv in self.cvs:
            y = conv(self.pool(y))
            features.append(y)
        return self.cv2(torch.cat(features, 1))


class RepConv(nn.Module):
    """
    RepConv module with training and deploy modes.

    This module is used in RT-DETR and can fuse convolutions during inference for efficiency.

    Attributes:
        conv1 (Conv): 3x3 convolution.
        conv2 (Conv): 1x1 convolution.
        bn (nn.BatchNorm2d, optional): Batch normalization for identity branch.
        act (nn.Module): Activation function.
        default_act (nn.Module): Default activation function (SiLU).

    References:
        https://github.com/DingXiaoH/RepVGG/blob/main/repvgg.py
    """

    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=3, s=1, p=1, g=1, d=1, act=True, bn=False, deploy=False):
        """
        Initialize RepConv module with given parameters.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            k (int): Kernel size.
            s (int): Stride.
            p (int): Padding.
            g (int): Groups.
            d (int): Dilation.
            act (bool | nn.Module): Activation function.
            bn (bool): Use batch normalization for identity branch.
            deploy (bool): Deploy mode for inference.
        """
        super().__init__()
        assert k == 3 and p == 1
        self.g = g
        self.c1 = c1
        self.c2 = c2
        self.act = self.default_act if act is True else act if isinstance(
            act, nn.Module) else nn.Identity()

        self.bn = nn.BatchNorm2d(
            num_features=c1) if bn and c2 == c1 and s == 1 else None
        self.conv1 = Conv(c1, c2, k, s, p=p, g=g, act=False)
        self.conv2 = Conv(c1, c2, 1, s, p=(p - k // 2), g=g, act=False)

    def forward_fuse(self, x):
        """
        Forward pass for deploy mode.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return self.act(self.conv(x))

    def forward(self, x):
        """
        Forward pass for training mode.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        id_out = 0 if self.bn is None else self.bn(x)
        return self.act(self.conv1(x) + self.conv2(x) + id_out)

    def get_equivalent_kernel_bias(self):
        """
        Calculate equivalent kernel and bias by fusing convolutions.

        Returns:
            (torch.Tensor): Equivalent kernel
            (torch.Tensor): Equivalent bias
        """
        kernel3x3, bias3x3 = self._fuse_bn_tensor(self.conv1)
        kernel1x1, bias1x1 = self._fuse_bn_tensor(self.conv2)
        kernelid, biasid = self._fuse_bn_tensor(self.bn)
        return kernel3x3 + self._pad_1x1_to_3x3_tensor(kernel1x1) + kernelid, bias3x3 + bias1x1 + biasid

    @staticmethod
    def _pad_1x1_to_3x3_tensor(kernel1x1):
        """
        Pad a 1x1 kernel to 3x3 size.

        Args:
            kernel1x1 (torch.Tensor): 1x1 convolution kernel.

        Returns:
            (torch.Tensor): Padded 3x3 kernel.
        """
        if kernel1x1 is None:
            return 0
        else:
            return torch.nn.functional.pad(kernel1x1, [1, 1, 1, 1])

    @property
    def compile_config(self):
        """
        Returns:
            compile compile_configs.
        """
        config = {
            'dynamic': False,
            'backend': "cudagraphs",
            'fullgraph': True,
        }
        return config
    

    def _fuse_bn_tensor(self, branch):
        """
        Fuse batch normalization with convolution weights.

        Args:
            branch (Conv | nn.BatchNorm2d | None): Branch to fuse.

        Returns:
            kernel (torch.Tensor): Fused kernel.
            bias (torch.Tensor): Fused bias.
        """
        if branch is None:
            return 0, 0
        if isinstance(branch, Conv):
            kernel = branch.conv.weight
            running_mean = branch.bn.running_mean
            running_var = branch.bn.running_var
            gamma = branch.bn.weight
            beta = branch.bn.bias
            eps = branch.bn.eps
        elif isinstance(branch, nn.BatchNorm2d):
            if not hasattr(self, "id_tensor"):
                input_dim = self.c1 // self.g
                kernel_value = np.zeros(
                    (self.c1, input_dim, 3, 3), dtype=np.float32)
                for i in range(self.c1):
                    kernel_value[i, i % input_dim, 1, 1] = 1
                self.id_tensor = torch.from_numpy(
                    kernel_value).to(branch.weight.device)
            kernel = self.id_tensor
            running_mean = branch.running_mean
            running_var = branch.running_var
            gamma = branch.weight
            beta = branch.bias
            eps = branch.eps
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * t, beta - running_mean * gamma / std

    def fuse_convs(self):
        """Fuse convolutions for inference by creating a single equivalent convolution."""
        if hasattr(self, "conv"):
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        self.conv = nn.Conv2d(
            in_channels=self.conv1.conv.in_channels,
            out_channels=self.conv1.conv.out_channels,
            kernel_size=self.conv1.conv.kernel_size,
            stride=self.conv1.conv.stride,
            padding=self.conv1.conv.padding,
            dilation=self.conv1.conv.dilation,
            groups=self.conv1.conv.groups,
            bias=True,
        ).requires_grad_(False)
        self.conv.weight.data = kernel
        self.conv.bias.data = bias
        for para in self.parameters():
            para.detach_()
        self.__delattr__("conv1")
        self.__delattr__("conv2")
        if hasattr(self, "nm"):
            self.__delattr__("nm")
        if hasattr(self, "bn"):
            self.__delattr__("bn")
        if hasattr(self, "id_tensor"):
            self.__delattr__("id_tensor")


class Ls(nn.Module):
    def __init__(self, c=128, init=0.1):
        super().__init__()
        self.ls = nn.Parameter(init * torch.ones((1, c, 1, 1)))

    def forward(self, x):
        return self.ls * x


class RepConvX(nn.Module):
    def __init__(self, *args, n=1, add=True, **kwargs):
        super().__init__()
        self.reps = nn.Sequential(
            *[RepConv(*args, **kwargs) for _ in range(n)])
        self.add = add
        self.ls = Ls(args[0]) if add else nn.Identity()

    def forward(self, x):
        return x + self.ls(self.reps(x)) if self.add else self.reps(x)


class DepthwiseConvX(nn.Module):
    def __init__(self, *args, n=1, add=True, **kwargs):
        super().__init__()
        in_channels, out_channels = args[:2]
        stride = args[3] if len(args) > 3 else 1
        self.reps = nn.Sequential(*[
            Conv(in_channels, out_channels, 5, s=stride,
                 g=in_channels)
            for _ in range(n)
        ])
        self.add = add
        self.ls = Ls(in_channels) if add else nn.Identity()

    def forward(self, x):
        return x + self.ls(self.reps(x)) if self.add else self.reps(x)


class RDBlock(nn.Module):
    def __init__(self, in_channels, channels, kernel_size=3, stride=1, n1=1, n2=1, r=0.5):
        super().__init__()
        h = int(channels * r)
        block = RepConvX if h <= TH_CHANNEL else DepthwiseConvX
        self.cv1 = Conv(in_channels, int(h * 2), 1)
        self.block = nn.ModuleList(
            [block(h, h, kernel_size, stride, n=n1) for _ in range(n2)])
        self.cv3 = Conv(int(h * (n2 + 2)), channels, 1)

    def forward(self, x):
        x2 = list(self.cv1(x).chunk(2, 1))
        x2.extend(m(x2[-1]) for m in self.block)
        return self.cv3(torch.cat(x2, 1))


@MODELS.register_module()
class DDRNetLanding(BaseModule):
    """Improved DDRNet backbone for UAV landing (DDRNet-Landing).

    Based on `Deep Dual-resolution Networks for Real-time and Accurate
    Semantic Segmentation of Road Scenes <http://arxiv.org/abs/2101.06085>`_
    and modified from https://github.com/ydhongHIT/DDRNet.

    Compared with the original DDRNet, this backbone introduces:
    1) RDBlock: a reparameterizable/depthwise base block that adaptively
       selects RepConv (small channels) or DWConv (large channels).
    2) Fast-DAPPM: a serial pooling-convolution pyramid pooling module that
       replaces the parallel multibranch DAPPM for efficient context
       aggregation.

    Args:
        in_channels (int): Number of input image channels. Default: 3.
        channels: (int): The base channels of DDRNet. Default: 32.
        ppm_channels (int): The channels of PPM module. Default: 128.
        align_corners (bool): align_corners argument of F.interpolate.
            Default: False.
        norm_cfg (dict): Config dict to build norm layer.
            Default: dict(type='BN', requires_grad=True).
        act_cfg (dict): Config dict for activation layer.
            Default: dict(type='ReLU', inplace=True).
        init_cfg (dict, optional): Initialization config dict.
            Default: None.
    """

    def __init__(self,
                 in_channels: int = 3,
                 channels: int = 32,
                 ppm_channels: int = 128,
                 align_corners: bool = False,
                 norm_cfg: OptConfigType = dict(type='BN', requires_grad=True),
                 act_cfg: OptConfigType = dict(type='ReLU', inplace=True),
                 init_cfg: OptConfigType = None,
                 fast_ppm: bool = False,
                 mpm_branch: bool = False,
                 rep_n1: int = 1):
        super().__init__(init_cfg)

        self.in_channels = in_channels
        self.ppm_channels = ppm_channels
        self.fast_ppm = fast_ppm
        self.mpm_branch = mpm_branch
        self.rep_n1 = rep_n1
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg
        self.align_corners = align_corners

        # stage 0-2
        self.stem = self._make_stem_layer(
            in_channels, channels, n1=rep_n1, num_blocks=2)
        self.relu = nn.Identity()

        # low resolution(context) branch
        self.context_branch_layers = nn.ModuleList()
        for i in range(3):
            self.context_branch_layers.append(
                self._make_layer(
                    block=RDBlock,
                    inplanes=channels * 2**(i + 1),
                    planes=channels * 2**(i + 2),
                    n1=rep_n1,
                    n2=2,
                    stride=2))

        # bilateral fusion
        self.compression_1 = Conv(
            channels * 4,
            channels * 2,
            1)
        self.down_1 = Conv(
            channels * 2,
            channels * 4,
            3,
            2)

        self.compression_2 = Conv(
            channels * 8,
            channels * 2,
            1,
        )
        self.down_2 = nn.Sequential(
            Conv(
                channels * 2,
                channels * 4,
                3,
                2,
            ),
            Conv(
                channels * 4,
                channels * 8,
                3,
                2,
            ),
        )

        # high resolution(spatial) branch
        self.spatial_branch_layers = nn.ModuleList()
        for i in range(3):
            self.spatial_branch_layers.append(
                self._make_layer(
                    block=RDBlock,
                    inplanes=channels * 2,
                    planes=channels * 2 if i < 2 else channels * 4,
                    n1=rep_n1,
                    n2=2
                ))

        if fast_ppm:
            ppm_class = FastDAPPM
        else:
            ppm_class = DAPPM
        self.spp = ppm_class(channels * 16, ppm_channels, channels * 4)

    def _make_stem_layer(self, in_channels, channels, num_blocks, n1):
        layers = [
            Conv(
                in_channels,
                channels,
                3,
                2,
            ),
            Conv(
                channels,
                channels,
                3,
                2,)
        ]

        layers.extend([
            self._make_layer(RDBlock, channels, channels,
                             n1=n1, n2=num_blocks),
            nn.Identity(),
            self._make_layer(
                RDBlock, channels, channels * 2, n1=n1, n2=num_blocks, stride=2),
            nn.Identity(),
        ])

        return nn.Sequential(*layers)

    def _make_layer(self, block, inplanes, planes, n1, n2, stride=1):
        layers = [
            Conv(inplanes, planes, 3, 2)
        ] if stride == 2 else []
        layers.append(
            block(
                in_channels=planes if stride == 2 else inplanes,
                channels=planes,
                stride=1,
                n1=n1,
                n2=n2
            ))

        return nn.Sequential(*layers)

    def fuse(self, compile_model: bool = True):
        """Fuse RepConv branches for inference after loading a checkpoint.

        Call this explicitly on an evaluation-mode backbone. Validation hooks
        must not call it because training resumes after validation.
        """
        if self.training:
            raise RuntimeError('Call eval() before fusing DDRNetLanding.')
        if getattr(self, '_is_fused', False):
            return self

        rep_convs = [module for module in self.modules()
                     if isinstance(module, RepConv)]
        if compile_model and rep_convs and not torch.cuda.is_available():
            raise RuntimeError(
                'The cudagraphs compile backend requires CUDA. '
                'Use fuse(compile_model=False) for eager inference.')

        for module in rep_convs:
            module.fuse_convs()
            module.forward = module.forward_fuse

        if compile_model and rep_convs:
            self.forward = torch.compile(self.forward,
                                         **rep_convs[0].compile_config)

        self._is_fused = True
        return self

    def forward(self, x):
        """Forward function."""
        out_size = (x.shape[-2] // 8, x.shape[-1] // 8)

        # stage 0-2
        x = self.stem(x)

        # stage3
        x_c = self.context_branch_layers[0](x)
        x_s = self.spatial_branch_layers[0](x)
        comp_c = self.compression_1(self.relu(x_c))
        x_c = x_c + self.down_1(self.relu(x_s))
        x_s = x_s + resize(
            comp_c,
            size=out_size,
            mode='bilinear',
            align_corners=self.align_corners)
        if self.training:
            temp_context = x_s.clone()

        # stage4
        x_c = self.context_branch_layers[1](self.relu(x_c))
        x_s = self.spatial_branch_layers[1](self.relu(x_s))
        comp_c = self.compression_2(self.relu(x_c))
        x_c = x_c + self.down_2(self.relu(x_s))
        x_s = x_s + resize(
            comp_c,
            size=out_size,
            mode='bilinear',
            align_corners=self.align_corners)

        # stage5
        x_s = self.spatial_branch_layers[2](self.relu(x_s))
        x_c = self.context_branch_layers[2](self.relu(x_c))
        x_c = self.spp(x_c)
        x_c = resize(
            x_c,
            size=out_size,
            mode='bilinear',
            align_corners=self.align_corners)

        return (temp_context, x_s + x_c) if self.training else x_s + x_c
