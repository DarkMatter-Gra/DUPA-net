# ---------------------------------------------------------------
# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
#
# This file has been modified from a file in the Score SDE library
# which was released under the Apache License.
#
# Source:
# https://github.com/yang-song/score_sde_pytorch/blob/main/models/layerspp.py
#
# The license for the original version of this file can be
# found in this directory (LICENSE_Apache). The modifications
# to this file are subject to the same Apache License.
# ---------------------------------------------------------------

# coding=utf-8
# Copyright 2020 The Google Research Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# pylint: skip-file
''' Codes adapted from https://github.com/yang-song/score_sde_pytorch/blob/main/models/ncsnpp.py
'''

from . import utils, layers, layerspp, dense_layer
import torch.nn as nn
import functools
import torch
import numpy as np

from .nn import normalization, zero_module, conv_nd, SiLU, conv_transpose_nd

ResnetBlockDDPM = layerspp.ResnetBlockDDPMpp_Adagn
ResnetBlockBigGAN = layerspp.ResnetBlockBigGANpp_Adagn
ResnetBlockBigGAN_one = layerspp.ResnetBlockBigGANpp_Adagn_one
Combine = layerspp.Combine
conv3x3 = layerspp.conv3x3
conv1x1 = layerspp.conv1x1
get_act = layers.get_act
default_initializer = layers.default_init
dense = dense_layer.dense


class PixelNorm(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input):
        return input / torch.sqrt(torch.mean(input ** 2, dim=1, keepdim=True) + 1e-8)


class AdaptiveFeatureFusion(nn.Module):
    """
    自适应特征融合模块 (AFF)
    使用通道注意力和空间注意力机制动态融合多尺度特征
    """
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.channels = channels
        
        # 通道注意力分支
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1),
            nn.Sigmoid()
        )
        
        # 空间注意力分支
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, 1, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        """
        Args:
            x: 输入特征 [B, C, H, W]
        Returns:
            融合后的特征
        """
        # 通道注意力
        ca = self.channel_attention(x)
        x_ca = x * ca
        
        # 空间注意力
        sa = self.spatial_attention(x)
        x_sa = x * sa
        
        # 融合两种注意力
        out = x_ca + x_sa
        return out


class MultiScaleFeatureFusion(nn.Module):
    """
    多尺度特征融合模块
    融合ResNet50不同层的特征，显著提升分割精度
    """
    def __init__(self, in_channels_list, out_channels):
        """
        Args:
            in_channels_list: 各层输入通道数列表 [512, 1024, 2048] for ResNet50 layer2, layer3, layer4
            out_channels: 输出通道数
        """
        super().__init__()
        
        # 为每个尺度创建1x1卷积调整通道数
        self.conv_layers = nn.ModuleList([
            nn.Conv2d(in_ch, out_channels, 1) for in_ch in in_channels_list
        ])
        
        # 归一化层
        self.norms = nn.ModuleList([
            nn.BatchNorm2d(out_channels) for _ in in_channels_list
        ])
        
        # 融合后的卷积
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(out_channels * len(in_channels_list), out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, features, target_size):
        """
        Args:
            features: 多尺度特征列表 [(B, C1, H1, W1), (B, C2, H2, W2), ...]
            target_size: 目标输出尺寸 (H, W)
        Returns:
            融合后的特征 (B, out_channels, H, W)
        """
        processed_features = []
        
        for feat, conv, norm in zip(features, self.conv_layers, self.norms):
            # 确保输入是float32类型
            feat = feat.float()
            # 调整通道数
            feat = conv(feat)
            feat = norm(feat)
            # 上采样到统一尺寸
            feat = nn.functional.interpolate(feat, size=target_size, mode='bilinear', align_corners=False)
            processed_features.append(feat)
        
        # 拼接所有尺度的特征
        fused = torch.cat(processed_features, dim=1)
        # 通过融合卷积
        fused = self.fusion_conv(fused)
        
        return fused


class DynamicNorm(nn.Module):
    """
    动态归一化层
    根据扩散时间步 t 动态生成放射变换参数 (γt, δt)
    """
    def __init__(self, num_features, t_emb_dim):
        super().__init__()
        self.num_features = num_features
        self.layer_norm = nn.LayerNorm(num_features, elementwise_affine=False)
        
        # 用时间嵌入生成放射变换参数
        self.gamma_net = nn.Sequential(
            nn.Linear(t_emb_dim, t_emb_dim // 2),
            nn.SiLU(),
            nn.Linear(t_emb_dim // 2, num_features)
        )
        
        self.delta_net = nn.Sequential(
            nn.Linear(t_emb_dim, t_emb_dim // 2),
            nn.SiLU(),
            nn.Linear(t_emb_dim // 2, num_features)
        )
        
        # 初始化为恒等变换
        nn.init.zeros_(self.gamma_net[-1].weight)
        nn.init.ones_(self.gamma_net[-1].bias)
        nn.init.zeros_(self.delta_net[-1].weight)
        nn.init.zeros_(self.delta_net[-1].bias)
        
    def forward(self, x, t_emb):
        """
        Args:
            x: 输入特征 [B, C, H, W]
            t_emb: 时间嵌入 [B, t_emb_dim]
        Returns:
            归一化后的特征
        """
        # 转换维度以便LayerNorm处理
        B, C, H, W = x.shape
        x_flat = x.permute(0, 2, 3, 1).reshape(-1, C)  # [B*H*W, C]
        
        # LayerNorm
        x_norm = self.layer_norm(x_flat)
        
        # 生成放射变换参数
        gamma = self.gamma_net(t_emb)  # [B, C]
        delta = self.delta_net(t_emb)  # [B, C]
        
        # 扩展维度以匹配特征图
        gamma = gamma.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, C]
        delta = delta.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, C]
        
        # 应用放射变换
        x_norm = x_norm.reshape(B, H, W, C)  # [B, H, W, C]
        out = gamma * x_norm + delta
        out = out.permute(0, 3, 1, 2)  # [B, C, H, W]
        
        return out


class AttentionGate(nn.Module):
    """
    注意力门控模块
    用于过滤跳跃连接中的特征，只保留与分割目标最相关的区域
    """
    def __init__(self, F_g, F_l, F_int):
        """
        Args:
            F_g: 门控信号(来自更深层)的通道数
            F_l: 跳跃连接特征的通道数
            F_int: 中间层通道数
        """
        super().__init__()
        
        # 门控信号处理分支（增强版 - 添加ReLU）
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int),
            nn.ReLU(inplace=True)
        )
        
        # 跳跃连接特征处理分支（增强版 - 添加ReLU）
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int),
            nn.ReLU(inplace=True)
        )
        
        # 注意力权重计算（增强版 - 添加中间层提升表达能力）
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, F_int // 2, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(F_int // 2, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        
        # 残差连接的缩放因子（提升训练稳定性）
        self.alpha = nn.Parameter(torch.tensor(0.1))
        
    def forward(self, g, x):
        """
        Args:
            g: 门控信号 (来自更深层的特征) [B, F_g, H_g, W_g]
            x: 跳跃连接特征 [B, F_l, H_x, W_x]
        Returns:
            经过注意力加权的特征 [B, F_l, H_x, W_x]
        """
        # 将门控信号上采样到跳跃连接特征的尺寸
        if g.shape[2:] != x.shape[2:]:
            g = nn.functional.interpolate(g, size=x.shape[2:], mode='bilinear', align_corners=False)
        
        # 处理门控信号和跳跃连接特征
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        
        # 计算注意力权重（更精细的融合）
        psi = self.psi(g1 + x1)
        
        # 应用注意力权重，并添加残差连接提升梯度流
        x_attended = x * psi + x * (1 - psi) * self.alpha
        
        return x_attended


class ModuleSequential(nn.Sequential):
    """
  """

    def forward(self, x):
        for layer in self:
            x = layer(x)
        return x


class ResBlockEncoder(nn.Module):
    """
    A residual block specifically is designed for the encoder to have similar architecture as the Unet encoder
     that can optionally change the number of channels. The difference is that it does not have time embedding.

    :param channels: the number of input channels.
    :param dropout: the rate of dropout.
    :param out_channels: if specified, the number of out channels.
    :param use_conv: if True and out_channels is specified, use a spatial
        convolution instead of a smaller 1x1 convolution to change the
        channels in the skip connection.
    :param dims: determines if the signal is 1D, 2D, or 3D.
    :param use_checkpoint: if True, use gradient checkpointing on this module.
    """

    def __init__(
            self,
            channels,
            dropout,
            out_channels=None,
            use_conv=False,
            use_scale_shift_norm=False,
            dims=2,
            use_checkpoint=False,
    ):
        super().__init__()
        self.channels = channels
        self.dropout = dropout
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.use_checkpoint = use_checkpoint
        self.use_scale_shift_norm = use_scale_shift_norm

        self.in_layers = nn.Sequential(normalization(channels), SiLU(),
                                       conv_nd(dims, channels, self.out_channels, 3, padding=1), )

        self.out_layers = nn.Sequential(normalization(self.out_channels), SiLU(), nn.Dropout(p=dropout),
                                        zero_module(
                                            conv_nd(dims, self.out_channels, self.out_channels, 3, padding=1)), )

        if self.out_channels == channels:
            self.skip_connection = nn.Identity()
        elif use_conv:
            self.skip_connection = conv_nd(dims, channels, self.out_channels, 3, padding=1)
        else:
            self.skip_connection = conv_nd(dims, channels, self.out_channels, 1)

    def forward(self, x):
        """
    Apply the block to a Tensor, conditioned on a timestep embedding.

    :param x: an [N x C x ...] Tensor of features.
    :return: an [N x C x ...] Tensor of outputs.
    """
        h = self.in_layers(x)
        h = self.out_layers(h)
        return self.skip_connection(x) + h


@utils.register_model(name='ncsnpp')
class NCSNpp(nn.Module):
    """NCSN++ model"""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.not_use_tanh = config.not_use_tanh
        self.act = act = nn.SiLU()
        self.z_emb_dim = z_emb_dim = config.z_emb_dim

        self.nf = nf = config.num_channels_dae
        ch_mult = config.ch_mult
        self.num_res_blocks = num_res_blocks = config.num_res_blocks
        self.attn_resolutions = attn_resolutions = config.attn_resolutions
        dropout = config.dropout
        resamp_with_conv = config.resamp_with_conv
        self.num_resolutions = num_resolutions = len(ch_mult)
        self.all_resolutions = all_resolutions = [config.image_size // (2 ** i) for i in range(num_resolutions)]

        self.conditional = conditional = config.conditional  # noise-conditional
        fir = config.fir
        fir_kernel = config.fir_kernel
        self.skip_rescale = skip_rescale = config.skip_rescale
        self.resblock_type = resblock_type = config.resblock_type.lower()
        self.progressive = progressive = config.progressive.lower()
        self.progressive_input = progressive_input = config.progressive_input.lower()
        self.embedding_type = embedding_type = config.embedding_type.lower()
        init_scale = 0.
        assert progressive in ['none', 'output_skip', 'residual']
        assert progressive_input in ['none', 'input_skip', 'residual']
        assert embedding_type in ['fourier', 'positional']
        combine_method = config.progressive_combine.lower()
        combiner = functools.partial(Combine, method=combine_method)

        modules = []
        # timestep/noise_level embedding; only for continuous training
        if embedding_type == 'fourier':
            # Gaussian Fourier features embeddings.
            # assert config.training.continuous, "Fourier features are only used for continuous training."

            modules.append(layerspp.GaussianFourierProjection(
                embedding_size=nf, scale=config.fourier_scale
            ))
            embed_dim = 2 * nf

        elif embedding_type == 'positional':
            embed_dim = nf

        else:
            raise ValueError(f'embedding type {embedding_type} unknown.')

        if conditional:
            modules.append(nn.Linear(embed_dim, nf * 4))
            modules[-1].weight.data = default_initializer()(modules[-1].weight.shape)
            nn.init.zeros_(modules[-1].bias)
            modules.append(nn.Linear(nf * 4, nf * 4))
            modules[-1].weight.data = default_initializer()(modules[-1].weight.shape)
            nn.init.zeros_(modules[-1].bias)

        AttnBlock = functools.partial(layerspp.AttnBlockpp,
                                      init_scale=init_scale,
                                      skip_rescale=skip_rescale)

        Upsample = functools.partial(layerspp.Upsample,
                                     with_conv=resamp_with_conv, fir=fir, fir_kernel=fir_kernel)

        if progressive == 'output_skip':
            self.pyramid_upsample = layerspp.Upsample(fir=fir, fir_kernel=fir_kernel, with_conv=False)
        elif progressive == 'residual':
            pyramid_upsample = functools.partial(layerspp.Upsample,
                                                 fir=fir, fir_kernel=fir_kernel, with_conv=True)

        Downsample = functools.partial(layerspp.Downsample,
                                       with_conv=resamp_with_conv, fir=fir, fir_kernel=fir_kernel)

        if progressive_input == 'input_skip':
            self.pyramid_downsample = layerspp.Downsample(fir=fir, fir_kernel=fir_kernel, with_conv=False)
        elif progressive_input == 'residual':
            pyramid_downsample = functools.partial(layerspp.Downsample,
                                                   fir=fir, fir_kernel=fir_kernel, with_conv=True)

        if resblock_type == 'ddpm':
            ResnetBlock = functools.partial(ResnetBlockDDPM,
                                            act=act,
                                            dropout=dropout,
                                            init_scale=init_scale,
                                            skip_rescale=skip_rescale,
                                            temb_dim=nf * 4,
                                            zemb_dim=z_emb_dim)
        elif resblock_type == 'biggan':
            ResnetBlock = functools.partial(ResnetBlockBigGAN,
                                            act=act,
                                            dropout=dropout,
                                            fir=fir,
                                            fir_kernel=fir_kernel,
                                            init_scale=init_scale,
                                            skip_rescale=skip_rescale,
                                            temb_dim=nf * 4,
                                            zemb_dim=z_emb_dim)
        elif resblock_type == 'biggan_oneadagn':
            ResnetBlock = functools.partial(ResnetBlockBigGAN_one,
                                            act=act,
                                            dropout=dropout,
                                            fir=fir,
                                            fir_kernel=fir_kernel,
                                            init_scale=init_scale,
                                            skip_rescale=skip_rescale,
                                            temb_dim=nf * 4,
                                            zemb_dim=z_emb_dim)
        else:
            raise ValueError(f'resblock type {resblock_type} unrecognized.')


        # upsample attention
        # modules.append(nn.ConvTranspose2d(512, 1, kernel_size=4, stride=2, padding=1))
        # modules.append(nn.ConvTranspose2d(1, 1, kernel_size=4, stride=2, padding=1))


        # Conditional encoder

        dims = 2
        if self.config.dataset == 'monu':
            in_ch = 3  # RGB image
        else:
            in_ch = 1   # grayscale image
        
        # 使用ResNet50编码器（如果启用）
        self.use_resnet_encoder = getattr(config, 'use_resnet_encoder', True)
        if self.use_resnet_encoder:
            # 导入ResNet50编码器
            import sys
            import os
            sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
            from ResNet50_encoder import ResNet50Encoder
            
            # 创建一个简单的args对象用于ResNet50Encoder
            class EncoderArgs:
                def __init__(self, num_channels, nz, image_size):
                    self.num_channels = num_channels
                    self.nz = nz
                    self.image_size = image_size
            
            encoder_args = EncoderArgs(in_ch, nf, config.image_size)
            self.resnet_encoder = ResNet50Encoder(encoder_args, pretrained=True, freeze_layers=['layer1', 'layer2'])
            
            # 设置为仅特征提取模式，冻结不会被使用的fc_mu、fc_logvar等参数
            self.resnet_encoder.set_features_only_mode(enabled=True)
            
            # 多尺度特征融合模块（融合layer2, layer3, layer4）
            # ResNet50: layer2=512, layer3=1024, layer4=2048
            self.multiscale_fusion = MultiScaleFeatureFusion([512, 1024, 2048], nf)
            
            # 自适应特征融合模块
            self.aff = AdaptiveFeatureFusion(nf, reduction=16)
            
            # 动态归一化模块
            self.dynamic_norm = DynamicNorm(nf, nf * 4)
        else:
            # 原始的条件编码器
            modules.append(conv_nd(dims, in_ch, nf, 3, padding=1))
            self.cond_enc_layer_sizes = 0
            for _ in range(self.config.cond_enc_layers):
                for _ in range(self.config.cond_enc_num_res_blocks):
                    layers = [ResBlockEncoder(nf, dropout, dims=dims, use_checkpoint=False,
                                              out_channels=nf,
                                              use_scale_shift_norm=False)]
                    modules.append(ModuleSequential(*layers))
                    self.cond_enc_layer_sizes += 1

        # Down-sampling block
        channels = config.num_channels
        if progressive_input != 'none':
            input_pyramid_ch = channels

        modules.append(conv3x3(channels, nf))
        hs_c = [nf]

        in_ch = nf
        for i_level in range(num_resolutions):
            # Residual blocks for this resolution
            for i_block in range(num_res_blocks):
                out_ch = nf * ch_mult[i_level]
                modules.append(ResnetBlock(in_ch=in_ch, out_ch=out_ch))
                in_ch = out_ch

                if all_resolutions[i_level] in attn_resolutions:
                    modules.append(AttnBlock(channels=in_ch))
                hs_c.append(in_ch)

            if i_level != num_resolutions - 1:
                if resblock_type == 'ddpm':
                    modules.append(Downsample(in_ch=in_ch))
                else:
                    modules.append(ResnetBlock(down=True, in_ch=in_ch))

                if progressive_input == 'input_skip':
                    modules.append(combiner(dim1=input_pyramid_ch, dim2=in_ch))
                    if combine_method == 'cat':
                        in_ch *= 2

                elif progressive_input == 'residual':
                    modules.append(pyramid_downsample(in_ch=input_pyramid_ch, out_ch=in_ch))
                    input_pyramid_ch = in_ch

                hs_c.append(in_ch)

        in_ch = hs_c[-1]
        modules.append(ResnetBlock(in_ch=in_ch))
        modules.append(AttnBlock(channels=in_ch))
        modules.append(ResnetBlock(in_ch=in_ch))

        pyramid_ch = 0
        # Upsampling block
        # 保存hs_c用于计算注意力门控的通道数
        hs_c_copy = hs_c.copy()
        for i_level in reversed(range(num_resolutions)):
            for i_block in range(num_res_blocks + 1):
                out_ch = nf * ch_mult[i_level]
                modules.append(ResnetBlock(in_ch=in_ch + hs_c.pop(),
                                           out_ch=out_ch))
                in_ch = out_ch

            if all_resolutions[i_level] in attn_resolutions:
                modules.append(AttnBlock(channels=in_ch))

            if progressive != 'none':
                if i_level == num_resolutions - 1:
                    if progressive == 'output_skip':
                        modules.append(nn.GroupNorm(num_groups=min(in_ch // 4, 32),
                                                    num_channels=in_ch, eps=1e-6))
                        modules.append(conv3x3(in_ch, channels, init_scale=init_scale))
                        pyramid_ch = channels
                    elif progressive == 'residual':
                        modules.append(nn.GroupNorm(num_groups=min(in_ch // 4, 32),
                                                    num_channels=in_ch, eps=1e-6))
                        modules.append(conv3x3(in_ch, in_ch, bias=True))
                        pyramid_ch = in_ch
                    else:
                        raise ValueError(f'{progressive} is not a valid name.')
                else:
                    if progressive == 'output_skip':
                        modules.append(nn.GroupNorm(num_groups=min(in_ch // 4, 32),
                                                    num_channels=in_ch, eps=1e-6))
                        modules.append(conv3x3(in_ch, channels, bias=True, init_scale=init_scale))
                        pyramid_ch = channels
                    elif progressive == 'residual':
                        modules.append(pyramid_upsample(in_ch=pyramid_ch, out_ch=in_ch))
                        pyramid_ch = in_ch
                    else:
                        raise ValueError(f'{progressive} is not a valid name')

            if i_level != 0:
                if resblock_type == 'ddpm':
                    modules.append(Upsample(in_ch=in_ch))
                else:
                    modules.append(ResnetBlock(in_ch=in_ch, up=True))

        assert not hs_c

        if progressive != 'output_skip':
            modules.append(nn.GroupNorm(num_groups=min(in_ch // 4, 32),
                                        num_channels=in_ch, eps=1e-6))
            modules.append(conv3x3(in_ch, channels, init_scale=init_scale))

        self.all_modules = nn.ModuleList(modules)

        mapping_layers = [PixelNorm(),
                          dense(config.nz, z_emb_dim),
                          self.act, ]
        for _ in range(config.n_mlp):
            mapping_layers.append(dense(z_emb_dim, z_emb_dim))
            mapping_layers.append(self.act)
        self.z_transform = nn.Sequential(*mapping_layers)
        
        # 初始化注意力门控模块（用于密集跳跃连接）
        self.use_attention_gates = getattr(config, 'use_attention_gates', True)
        if self.use_attention_gates:
            self.attention_gates = nn.ModuleList()
            # 重建hs_c_copy来获取正确的通道数
            hs_c_for_ag = hs_c_copy.copy()
            in_ch_ag = hs_c_for_ag[-1]  # 中间层的输出通道，即第一个h的通道数
            
            for i_level in reversed(range(num_resolutions)):
                for i_block in range(num_res_blocks + 1):
                    out_ch = nf * ch_mult[i_level]
                    skip_ch = hs_c_for_ag.pop() if hs_c_for_ag else out_ch
                    
                    # 注意力门控：门控信号(g)是当前层的h，跳跃连接(x)是编码器特征
                    # F_g: 门控信号的通道数 (当前h的通道数，即上一次ResnetBlock的输出)
                    # F_l: 跳跃连接的通道数 (编码器特征)
                    # F_int: 中间层通道数
                    ag = AttentionGate(F_g=in_ch_ag, F_l=skip_ch, F_int=max(in_ch_ag // 2, 32))
                    self.attention_gates.append(ag)
                    # 更新in_ch_ag为当前ResnetBlock的输出，即下一次循环的h的通道数
                    in_ch_ag = out_ch

    def forward(self, x, time_cond, y, z):
        # timestep/noise_level embedding; only for continuous training
        zemb = self.z_transform(z)
        modules = self.all_modules
        m_idx = 0

        # ### Time embedding
        if self.embedding_type == 'fourier':
            # Gaussian Fourier features embeddings.
            used_sigmas = time_cond
            temb = modules[m_idx](torch.log(used_sigmas))
            m_idx += 1

        elif self.embedding_type == 'positional':
            # Sinusoidal positional embeddings.
            timesteps = time_cond

            temb = layers.get_timestep_embedding(timesteps, self.nf)

        else:
            raise ValueError(f'embedding type {self.embedding_type} unknown.')

        if self.conditional:
            temb = modules[m_idx](temb) # linear layer 1
            m_idx += 1
            temb = modules[m_idx](self.act(temb)) # linear layer 2
            m_idx += 1
        else:
            temb = None

        if not self.config.centered:
            # If input data is in [0, 1], it will change it to [-1, 1].
            x = 2 * x - 1.

        # ### Condition encoder (增强的多尺度特征提取)
        if self.use_resnet_encoder:
            # 提取多尺度特征 [layer2, layer3, layer4]
            multiscale_features = self.resnet_encoder.forward(y, return_multiscale=True)
            # multiscale_features: [(B,512,32,32), (B,1024,16,16), (B,2048,8,8)] for 256x256 input
            
            # 融合多尺度特征到统一的空间尺寸
            spatial_size = self.config.image_size // 32  # 8 for 256x256
            h = self.multiscale_fusion(multiscale_features, (spatial_size, spatial_size))  # [B, nf, 8, 8]
            
            # 应用自适应特征融合
            h = self.aff(h)  # [B, nf, 8, 8]
            
            # 应用动态归一化
            h = self.dynamic_norm(h, temb)  # [B, nf, 8, 8]
            
            # 上采样到与输入相同的尺寸
            h = nn.functional.interpolate(h, size=(x.shape[2], x.shape[3]), mode='bilinear', align_corners=False)
        else:
            # 原始条件编码器
            h = y
            for i in range(self.cond_enc_layer_sizes + 1):
                h = modules[m_idx](h)
                m_idx += 1

        # Downsampling block
        input_pyramid = None
        if self.progressive_input != 'none':
            input_pyramid = x

        hs = [modules[m_idx](x)]

        m_idx += 1
        for i_level in range(self.num_resolutions):
            # Residual blocks for this resolution
            # print(i_level)
            for i_block in range(self.num_res_blocks):
                if i_level == i_block == 0:
                    hs[-1] = h + hs[-1]
                h = modules[m_idx](hs[-1], temb, zemb)

                m_idx += 1
                if h.shape[-1] in self.attn_resolutions:
                    h = modules[m_idx](h)
                    m_idx += 1

                hs.append(h)

            if i_level != self.num_resolutions - 1:
                if self.resblock_type == 'ddpm':
                    h = modules[m_idx](hs[-1])
                    m_idx += 1
                else:
                    h = modules[m_idx](hs[-1], temb, zemb)
                    m_idx += 1

                if self.progressive_input == 'input_skip':
                    input_pyramid = self.pyramid_downsample(input_pyramid)
                    h = modules[m_idx](input_pyramid, h)
                    m_idx += 1

                elif self.progressive_input == 'residual':
                    input_pyramid = modules[m_idx](input_pyramid)
                    m_idx += 1
                    if self.skip_rescale:
                        input_pyramid = (input_pyramid + h) / np.sqrt(2.)
                    else:
                        input_pyramid = input_pyramid + h
                    h = input_pyramid

                hs.append(h)

        h = hs[-1]
        h = modules[m_idx](h, temb, zemb)
        m_idx += 1
        h = modules[m_idx](h)
        m_idx += 1
        h = modules[m_idx](h, temb, zemb)
        m_idx += 1

        pyramid = None

        # Upsampling block with attention gates and dense skip connections
        ag_idx = 0  # 注意力门控索引
        for i_level in reversed(range(self.num_resolutions)):
            for i_block in range(self.num_res_blocks + 1):
                # 获取跳跃连接特征
                skip_feature = hs.pop()
                
                # 如果启用注意力门控，应用注意力门控
                if self.use_attention_gates and ag_idx < len(self.attention_gates):
                    skip_feature = self.attention_gates[ag_idx](h, skip_feature)
                    ag_idx += 1
                
                # 密集跳跃连接：将当前特征与经过注意力门控的跳跃连接特征拼接
                h = modules[m_idx](torch.cat([h, skip_feature], dim=1), temb, zemb)
                m_idx += 1

            if h.shape[-1] in self.attn_resolutions:
                h = modules[m_idx](h)
                m_idx += 1

            if self.progressive != 'none':
                if i_level == self.num_resolutions - 1:
                    if self.progressive == 'output_skip':
                        pyramid = self.act(modules[m_idx](h))
                        m_idx += 1
                        pyramid = modules[m_idx](pyramid)
                        m_idx += 1
                    elif self.progressive == 'residual':
                        pyramid = self.act(modules[m_idx](h))
                        m_idx += 1
                        pyramid = modules[m_idx](pyramid)
                        m_idx += 1
                    else:
                        raise ValueError(f'{self.progressive} is not a valid name.')
                else:
                    if self.progressive == 'output_skip':
                        pyramid = self.pyramid_upsample(pyramid)
                        pyramid_h = self.act(modules[m_idx](h))
                        m_idx += 1
                        pyramid_h = modules[m_idx](pyramid_h)
                        m_idx += 1
                        pyramid = pyramid + pyramid_h
                    elif self.progressive == 'residual':
                        pyramid = modules[m_idx](pyramid)
                        m_idx += 1
                        if self.skip_rescale:
                            pyramid = (pyramid + h) / np.sqrt(2.)
                        else:
                            pyramid = pyramid + h
                        h = pyramid
                    else:
                        raise ValueError(f'{self.progressive} is not a valid name')

            if i_level != 0:
                if self.resblock_type == 'ddpm':
                    h = modules[m_idx](h)
                    m_idx += 1
                else:
                    h = modules[m_idx](h, temb, zemb)
                    m_idx += 1

        assert not hs

        if self.progressive == 'output_skip':
            h = pyramid
        else:
            h = self.act(modules[m_idx](h))
            m_idx += 1
            h = modules[m_idx](h)
            m_idx += 1

        assert m_idx == len(modules)

        if not self.not_use_tanh:

            return torch.tanh(h)
        else:
            return h

    @property
    def inner_dtype(self):
        """
        Get the dtype used by the torso of the model.
        """
        return next(self.input_blocks.parameters()).dtype


        # import matplotlib.pyplot as plt
        #
        # plt.imshow(h.mean(1)[0].detach().cpu())
        # plt.show()