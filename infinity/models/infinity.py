"""
Definition of Infinity transformer model.
"""

import math
import random
import time
from contextlib import nullcontext
from functools import partial
from typing import List, Optional, Tuple, Union, Dict, Any
import os
import cv2

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models import register_model
from torch.utils.checkpoint import checkpoint
from PIL import Image
import numpy as np
from torch.nn.attention.flex_attention import flex_attention
from PIL import Image as PImage
from torchvision.transforms.functional import to_tensor

import infinity.utils.dist as dist
from infinity.utils.dist import for_visualize
from infinity.models.basic import flash_attn_func, flash_fused_op_installed, AdaLNBeforeHead, CrossAttnBlock, SelfAttnBlock, CrossAttention, FastRMSNorm, precompute_rope2d_freqs_grid
from infinity.utils import misc
from infinity.models.flex_attn import FlexAttn
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w, h_div_w_templates

from infinity.models.bitwise_self_correction import BitwiseSelfCorrection, BitwiseSelfCorrection_forcon, BitwiseSelfCorrection_forreplace, BitwiseSelfCorrection_forres,BitwiseSelfCorrection_re,BitwiseSelfCorrection_re_test

import time

from PIL import Image as PImage
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w, get_h_div_w_template2indices, h_div_w_templates
from torchvision.transforms.functional import to_tensor

try:
    from infinity.models.fused_op import fused_ada_layer_norm, fused_ada_rms_norm
except:
    fused_ada_layer_norm, fused_ada_rms_norm = None, None



class MultiInpIdentity(nn.Module):
    def forward(self, x, *args, **kwargs):
        return x


class TextAttentivePool(nn.Module):
    def __init__(self, Ct5: int, D: int):
        super().__init__()
        self.Ct5, self.D = Ct5, D
        if D > 4096:
            self.head_dim = 64 
        else:
            self.head_dim = 128

        self.num_heads = Ct5 // self.head_dim
        self.ca = CrossAttention(for_attn_pool=True, embed_dim=self.D, kv_dim=Ct5, num_heads=self.num_heads)
    def forward(self, ca_kv):
        return self.ca(None, ca_kv).squeeze(1)

class SharedAdaLin(nn.Linear):
    def forward(self, cond_BD):
        C = self.weight.shape[0] // 6
        return super().forward(cond_BD).reshape(-1, 1, 6, C)   # B16C


class MultipleLayers_con(nn.Module):
    def __init__(self, ls, num_blocks_in_a_chunk, index):
        super().__init__()
        self.module = nn.ModuleList()
        for i in range(index, index+num_blocks_in_a_chunk):
            self.module.append(ls[i])

    def forward(self, x, cond_BD, ca_kv, attn_bias_or_two_vector, attn_fn=None, scale_schedule=None, checkpointing_full_block=False, rope2d_freqs_grid=None,si=0):
        h = x
        h_list=[]
        for m in self.module:
            if self.training:
                if checkpointing_full_block:
                    h = torch.utils.checkpoint.checkpoint(m, h, cond_BD, ca_kv, attn_bias_or_two_vector, attn_fn, scale_schedule, rope2d_freqs_grid, use_reentrant=False)
                else:
                    h = m(h, cond_BD, ca_kv, attn_bias_or_two_vector, attn_fn, scale_schedule, rope2d_freqs_grid)
            else:
                h = m(h, cond_BD, ca_kv, attn_bias_or_two_vector, attn_fn, scale_schedule, rope2d_freqs_grid,scale_ind=si)
            h_list.append(h)
        return h, h_list

class MultipleLayers_cat(nn.Module):
    def __init__(self, ls, num_blocks_in_a_chunk, index):
        super().__init__()
        self.module = nn.ModuleList()
        for i in range(index, index+num_blocks_in_a_chunk):
            self.module.append(ls[i])
        self.C = 2048
        car_skip_norm = []
        car_skip_linear = []
        for _ in range(num_blocks_in_a_chunk):
            car_skip_norm.append(FP32_Layernorm(2 * self.C, elementwise_affine=True, eps=1e-6))
            car_skip_linear.append(nn.Linear(2 * self.C, self.C))
        self.car_skip_norm = nn.ModuleList(car_skip_norm)
        self.car_skip_linear = nn.ModuleList(car_skip_linear)



    def forward(self, x, cond_BD, ca_kv, attn_bias_or_two_vector, attn_fn=None, scale_schedule=None, checkpointing_full_block=False, rope2d_freqs_grid=None,con_x=None,si=0):
        control_index = 0

        h=x
        
        for m in self.module:

            # con_f = con_x[control_index]
            # cat = torch.cat([h, con_f], dim=-1)
            # cat = self.car_skip_norm[control_index](cat)
            # h = self.car_skip_linear[control_index](cat)
   
            # con_f = con_x[control_index]
            # cat = torch.cat([x, con_f], dim=-1)
            # cat = self.car_skip_norm[control_index](cat)
            # h = self.car_skip_linear[control_index](cat)

            # # # 保持前521个token变，only for train，前521个token是到256分辨率，推理的时候用scale来控制
            # preserve_tokens = 521
            # h[:,preserve_tokens:,:] = x[:,preserve_tokens:,:]

            # if si <= 7:  #for testing
            #     con_f = con_x[control_index]
            #     cat = torch.cat([x, con_f], dim=-1)
            #     cat = self.car_skip_norm[control_index](cat)
            #     h = self.car_skip_linear[control_index](cat)
            # else:
            #     h=x

            # print(f"x.shape: {x.shape}")

            if self.training:
                if checkpointing_full_block:
                    h = torch.utils.checkpoint.checkpoint(m, h, cond_BD, ca_kv, attn_bias_or_two_vector, attn_fn, scale_schedule, rope2d_freqs_grid, use_reentrant=False)
                else:
                    h = m(h, cond_BD, ca_kv, attn_bias_or_two_vector, attn_fn, scale_schedule, rope2d_freqs_grid)
            else:
                h = m(h, cond_BD, ca_kv, attn_bias_or_two_vector, attn_fn, scale_schedule, rope2d_freqs_grid,scale_ind=si)
            
            control_index += 1
        return h

class MultipleLayers(nn.Module):
    def __init__(self, ls, num_blocks_in_a_chunk, index):
        super().__init__()
        self.module = nn.ModuleList()
        for i in range(index, index+num_blocks_in_a_chunk):
            self.module.append(ls[i])

    def forward(self, x, cond_BD, ca_kv, attn_bias_or_two_vector, attn_fn=None, scale_schedule=None, checkpointing_full_block=False, rope2d_freqs_grid=None,si=0):
        h=x
        for m in self.module:
            if self.training:
                if checkpointing_full_block:
                    h = torch.utils.checkpoint.checkpoint(m, h, cond_BD, ca_kv, attn_bias_or_two_vector, attn_fn, scale_schedule, rope2d_freqs_grid, use_reentrant=False)
                else:
                    h = m(h, cond_BD, ca_kv, attn_bias_or_two_vector, attn_fn, scale_schedule, rope2d_freqs_grid)
            else:
                h = m(h, cond_BD, ca_kv, attn_bias_or_two_vector, attn_fn, scale_schedule, rope2d_freqs_grid,scale_ind=si)
        return h


class FP32_Layernorm(nn.LayerNorm):
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        origin_dtype = inputs.dtype
        return F.layer_norm(inputs.float(), self.normalized_shape, self.weight.float(), self.bias.float(),
                            self.eps).to(origin_dtype)


class ImageControlEmbedding(nn.Module):
    def __init__(
        self,
        conditioning_embedding_channels: int,
        conditioning_channels: int = 3,
        block_out_channels: Tuple[int, ...] = (64, 128, 256, 512, 1024),
    ):
        super().__init__()
        self.conv_in = nn.Conv2d(conditioning_channels, block_out_channels[0], kernel_size=3, padding=1)
        
        self.blocks = nn.ModuleList([])
        for i in range(len(block_out_channels) - 1):
            channel_in = block_out_channels[i]
            channel_out = block_out_channels[i + 1]
            self.blocks.append(nn.Conv2d(channel_in, channel_in, kernel_size=3, padding=1))
            self.blocks.append(nn.Conv2d(channel_in, channel_out, kernel_size=3, padding=1, stride=2))

        self.conv_out = nn.Conv2d(block_out_channels[-1], conditioning_embedding_channels, kernel_size=3, padding=1)

    def forward(self, conditioning):
        embedding = self.conv_in(conditioning)
        embedding = F.silu(embedding)

        for block in self.blocks:
            embedding = block(embedding)
            embedding = F.silu(embedding)

        embedding = self.conv_out(embedding)
        return embedding



class Map_Transformer(nn.Module):
    def __init__(self, mlp_ratio=4.0, dropout=0):
        super().__init__()
        
        # 定义每个块的大小和对应的维度
        self.block_sizes = [1*1, 2*2, 4*4, 6*6, 8*8, 12*12, 16*16]
        
        # 根据块大小调整维度 - 较小的块使用较小的维度
        self.block_dims = [
            64,     # 1x1 块使用较小的维度
            128,    # 2x2 块
            256,    # 4x4 块
            384,    # 6x6 块
            512,    # 8x8 块
            768,    # 12x12 块
            1024    # 16x16 块
        ]
        
        # 计算块的索引范围
        self.block_indices = [0]
        running_sum = 0
        for size in self.block_sizes:
            running_sum += size
            self.block_indices.append(running_sum)
        
        # 输入维度
        self.input_dim = 32
        
        # 为每个块创建输入投影、Transformer和输出投影
        self.input_projections = nn.ModuleList()
        self.transformers = nn.ModuleList()
        self.output_projections = nn.ModuleList()
        
        for i, (size, dim) in enumerate(zip(self.block_sizes, self.block_dims)):
            # 输入投影
            self.input_projections.append(nn.Linear(self.input_dim, dim))
            
            # 调整Transformer层数和头数
            # 小块使用更少的层和头
            if size <= 4:  # 1x1和2x2块
                layers = 2
                heads = 2
            elif size <= 36:  # 4x4和6x6块
                layers = 4
                heads = 4
            else:  # 更大的块
                layers = 8
                heads = 8
            
            # 创建Transformer
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=dim,
                nhead=heads,
                dim_feedforward=int(dim * mlp_ratio),
                dropout=dropout,
                batch_first=True
            )
            self.transformers.append(nn.TransformerEncoder(encoder_layer, num_layers=layers))
            
            # 输出投影
            self.output_projections.append(nn.Linear(dim, self.input_dim))
        
    def forward(self, x):
        """
        x: [B, L, C] 输入特征
        """
        outputs = []
        
        # 分块处理
        for i in range(len(self.block_sizes)):
            start_idx = self.block_indices[i]
            end_idx = self.block_indices[i+1]
            
            # 提取当前块
            block = x[:, start_idx:end_idx, :]
            
            # 投影到更高维度
            block = self.input_projections[i](block)
            
            # 应用对应的Transformer
            transformed = self.transformers[i](block)
            
            # 投影回原始维度
            transformed = self.output_projections[i](transformed)
            
            outputs.append(transformed)
        
        # 重新组合所有块
        output = torch.cat(outputs, dim=1)
        
        return output


class Map_Transformer_residual(nn.Module): #160M
    def __init__(self, mlp_ratio=4.0, dropout=0):
        super().__init__()
        
        # # 定义每个输出的尺寸
        self.output_sizes = [1, 2, 4, 6, 8, 12, 16]  # 输出图像的边长
        # 定义每个输出的尺寸
        # self.output_sizes = [1, 2, 4, 6, 8, 12]  # 输出图像的边长
        
        # # 根据输出尺寸调整维度
        self.hidden_dims = [
            64,     # 1x1 输出
            128,    # 2x2 输出
            256,    # 4x4 输出
            384,    # 6x6 输出
            512,    # 8x8 输出
            768,    # 12x12 输出
            1024    # 16x16 输出
        ]
        # 根据输出尺寸调整维度
        # self.hidden_dims = [
        #     64,     # 1x1 输出
        #     128,    # 2x2 输出
        #     256,    # 4x4 输出
        #     384,    # 6x6 输出
        #     512,    # 8x8 输出
        #     768,    # 12x12 输出
        # ]
        
        # 输入通道数
        self.input_channels = 32
        
        # 使用简单的卷积层进行特征提取，确保权重维度正确
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(self.input_channels, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, self.input_channels, kernel_size=3, padding=1),
            nn.ReLU()
        )
        
        # 为每个输出尺寸创建处理模块
        self.feature_transforms = nn.ModuleList()
        self.adaptive_pools = nn.ModuleList()
        self.transformers = nn.ModuleList()
        self.output_projs = nn.ModuleList()
        
        for i, (size, dim) in enumerate(zip(self.output_sizes, self.hidden_dims)):
            # 特征转换
            self.feature_transforms.append(nn.Sequential(
                nn.Conv2d(self.input_channels, dim, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv2d(dim, dim, kernel_size=3, padding=1),
                nn.ReLU()
            ))
            
            # 自适应池化到目标尺寸
            self.adaptive_pools.append(nn.AdaptiveAvgPool2d((size, size)))
            
            # Transformer处理
            # 根据尺寸调整Transformer配置
            if size <= 4:
                layers = 2
                heads = 2
            elif size <= 8:
                layers = 4
                heads = 4
            else:
                layers = 6
                heads = 8
                
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=dim,
                nhead=heads,
                dim_feedforward=int(dim * mlp_ratio),
                dropout=dropout,
                batch_first=True
            )
            self.transformers.append(nn.TransformerEncoder(encoder_layer, num_layers=layers))
            
            # 输出投影
            self.output_projs.append(nn.Linear(dim, self.input_channels))
    
    def forward(self, x):
        """
        x: [B, C, H, W] 输入图像，其中C=32, H=W=16
        返回: 包含不同尺寸表示的列表，每个元素形状为 [B, C, size, size]
        """
        B, C, H, W = x.shape
        assert C == self.input_channels, f"输入通道数 {C} 与预期的 {self.input_channels} 不匹配"
        
        # 初始特征提取
        features = self.feature_extractor(x)
        
        outputs = []
        
        # 对每个输出尺寸进行处理
        for i, size in enumerate(self.output_sizes):
            # 特征转换
            transformed = self.feature_transforms[i](features)
            
            # 自适应池化到目标尺寸
            pooled = self.adaptive_pools[i](transformed)  # [B, dim, size, size]
            
            # 重塑为序列形式以输入Transformer
            dim = self.hidden_dims[i]
            seq = pooled.permute(0, 2, 3, 1).reshape(B, size*size, dim)  # [B, size*size, dim]
            
            # 应用Transformer
            transformed_seq = self.transformers[i](seq)  # [B, size*size, dim]
            
            # 投影回原始维度
            output_seq = self.output_projs[i](transformed_seq)  # [B, size*size, C]
            
            # 重塑为空间表示
            output = output_seq.reshape(B, size, size, C).permute(0, 3, 1, 2)  # [B, C, size, size]
            
            outputs.append(output.reshape(B, -1, self.input_channels))
        
        return outputs  # 返回包含所有尺寸表示的列表


class CrossScaleAttention(nn.Module):
    def __init__(self, dim_small, dim_large, heads=8, dropout=0.1):
        super().__init__()
        # 简化为单向交叉注意力：大分辨率特征关注小分辨率特征
        self.large_to_small = nn.TransformerDecoderLayer(
            d_model=dim_large,
            nhead=heads,
            dim_feedforward=int(dim_large * 2),  # 减小前馈网络大小
            dropout=dropout,
            batch_first=True
        )
        
        # 投影层
        self.proj_small_to_large = nn.Linear(dim_small, dim_large)
    
    def forward(self, small_feat, large_feat):
        """
        small_feat: [B, L_small, dim_small]
        large_feat: [B, L_large, dim_large]
        """
        # 维度调整用于交叉注意力
        small_proj = self.proj_small_to_large(small_feat)  # [B, L_small, dim_large]
        
        # 大分辨率特征关注小分辨率特征
        large_enhanced = self.large_to_small(
            large_feat,  # 查询 [B, L_large, dim_large]
            small_proj   # 键/值 [B, L_small, dim_large]
        )
        
        return small_feat, large_enhanced  # 小特征保持不变

class Map_Transformer_residual_for8B_CA(nn.Module): #300M
    def __init__(self, mlp_ratio=2.0, dropout=0.1):  # 减小mlp_ratio
        super().__init__()
        
        # 定义每个输出的尺寸
        self.output_sizes = [2, 4, 8, 12, 16, 24, 32]  # 输出图像的边长
        
        # 减小隐藏维度
        self.hidden_dims = [
            96,     # 2x2 输出
            192,    # 4x4 输出
            288,    # 8x8 输出
            384,    # 12x12 输出
            512,    # 16x16 输出
            640,    # 24x24 输出
            768     # 32x32 输出
        ]
        
        # 输入通道数
        self.input_channels = 14
        
        # 使用简单的卷积层进行特征提取
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(self.input_channels, 64, kernel_size=3, padding=1),
            nn.LayerNorm([64, 32, 32]),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.LayerNorm([128, 32, 32]),
            nn.GELU(),
            nn.Conv2d(128, self.input_channels, kernel_size=3, padding=1),
            nn.LayerNorm([self.input_channels, 32, 32]),
            nn.GELU()
        )
        
        # 为每个输出尺寸创建处理模块
        self.feature_transforms = nn.ModuleList()
        self.adaptive_pools = nn.ModuleList()
        self.transformers = nn.ModuleList()
        self.output_projs = nn.ModuleList()
        
        for i, (size, dim) in enumerate(zip(self.output_sizes, self.hidden_dims)):
            # 特征转换 - 简化为单层卷积
            self.feature_transforms.append(nn.Sequential(
                nn.Conv2d(self.input_channels, dim, kernel_size=3, padding=1),
                nn.LayerNorm([dim, 32, 32]),
                nn.GELU()
            ))
            
            # 自适应池化到目标尺寸
            self.adaptive_pools.append(nn.AdaptiveAvgPool2d((size, size)))
            
            # Transformer处理 - 减少层数和头数
            if size <= 4:
                layers = 2
                heads = 4
            elif size <= 12:
                layers = 3
                heads = 6
            elif size <= 24:
                layers = 4
                heads = 8
            else:
                layers = 6
                heads = 8
                
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=dim,
                nhead=heads,
                dim_feedforward=int(dim * mlp_ratio),
                dropout=dropout,
                batch_first=True
            )
            self.transformers.append(nn.TransformerEncoder(encoder_layer, num_layers=layers))
            
            # 输出投影
            self.output_projs.append(nn.Linear(dim, self.input_channels))
        
        # 添加交叉注意力模块 - 只在关键尺度之间添加
        self.cross_attentions = nn.ModuleList()
        # 只在三个关键位置添加交叉注意力
        cross_indices = [1, 3, 5]  # 4×4→8×8, 12×12→16×16, 24×24→32×32
        
        for i in cross_indices:
            dim_small = self.hidden_dims[i]
            dim_large = self.hidden_dims[i+1]
            
            # 确定注意力头数
            if dim_small <= 192:
                heads = 4
            elif dim_small <= 384:
                heads = 6
            else:
                heads = 8
                
            self.cross_attentions.append((i, CrossScaleAttention(
                dim_small, dim_large, heads=heads, dropout=dropout
            )))
    
    def forward(self, x):
        """
        x: [B, C, H, W] 输入图像，其中C=14, H=W=32
        返回: 包含不同尺寸表示的列表，每个元素形状为 [B, size*size, C]
        """
        B, C, H, W = x.shape
        assert C == self.input_channels, f"输入通道数 {C} 与预期的 {self.input_channels} 不匹配"
        
        # 初始特征提取
        features = self.feature_extractor(x)
        
        # 获取所有尺度的特征
        features_list = []
        for i, size in enumerate(self.output_sizes):
            # 特征转换
            transformed = self.feature_transforms[i](features)
            
            # 自适应池化到目标尺寸
            pooled = self.adaptive_pools[i](transformed)  # [B, dim, size, size]
            
            # 重塑为序列形式以输入Transformer
            dim = self.hidden_dims[i]
            seq = pooled.permute(0, 2, 3, 1).reshape(B, size*size, dim)  # [B, size*size, dim]
            
            # 应用Transformer
            transformed_seq = self.transformers[i](seq)  # [B, size*size, dim]
            
            features_list.append(transformed_seq)
        
        # 应用交叉注意力 (只在特定位置)
        for idx, cross_attn in self.cross_attentions:
            small_feat, large_feat = features_list[idx], features_list[idx+1]
            _, large_enhanced = cross_attn(small_feat, large_feat)
            features_list[idx+1] = large_enhanced
        
        # 投影到输出通道
        outputs = []
        for i, feat in enumerate(features_list):
            output_seq = self.output_projs[i](feat)  # [B, size*size, C]
            outputs.append(output_seq)
        
        return outputs  # 返回包含所有尺寸表示的列表



class Map_Transformer_residual_for8B(nn.Module):
    def __init__(self, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        
        # 定义每个输出的尺寸
        self.output_sizes = [2, 4, 8, 12, 16, 24, 32]  # 输出图像的边长
        
        # 隐藏维度范围从64到1024
        self.hidden_dims = [
            64,     # 2x2 输出
            128,    # 4x4 输出
            256,    # 8x8 输出
            384,    # 12x12 输出
            512,    # 16x16 输出
            768,    # 24x24 输出
            1024    # 32x32 输出
        ]
        
        # 输入通道数
        self.input_channels = 14
        
        # 特征提取器
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(self.input_channels, 64, kernel_size=3, padding=1),
            nn.LayerNorm([64, 32, 32]),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.LayerNorm([128, 32, 32]),
            nn.GELU(),
            nn.Conv2d(128, self.input_channels, kernel_size=3, padding=1),
            nn.LayerNorm([self.input_channels, 32, 32]),
            nn.GELU()
        )
        
        # 为每个输出尺寸创建处理模块
        self.feature_transforms = nn.ModuleList()
        self.adaptive_pools = nn.ModuleList()
        self.transformers = nn.ModuleList()
        self.output_projs = nn.ModuleList()
        
        for i, (size, dim) in enumerate(zip(self.output_sizes, self.hidden_dims)):
            # 特征转换
            self.feature_transforms.append(nn.Sequential(
                nn.Conv2d(self.input_channels, dim//2, kernel_size=3, padding=1),
                nn.LayerNorm([dim//2, 32, 32]),
                nn.GELU(),
                nn.Conv2d(dim//2, dim, kernel_size=3, padding=1),
                nn.LayerNorm([dim, 32, 32]),
                nn.GELU()
            ))
            
            # 自适应池化到目标尺寸
            self.adaptive_pools.append(nn.AdaptiveAvgPool2d((size, size)))
            
            # 根据特征图大小和维度调整Transformer配置
            if size <= 4:
                layers = 4 if size == 2 else 6  # 2×2用4层，4×4用6层
                heads = 4
            elif size <= 8:
                layers = 8
                heads = 8
            elif size <= 16:
                layers = 10 if size == 12 else 12  # 12×12用10层，16×16用12层
                heads = 8
            elif size <= 24:
                layers = 14
                heads = 12
            else:
                layers = 16
                heads = 16
                
            
            # 创建Transformer层
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=dim,
                nhead=heads,
                dim_feedforward=int(dim * mlp_ratio),
                dropout=dropout,
                batch_first=True
            )
            self.transformers.append(nn.TransformerEncoder(encoder_layer, num_layers=layers))
            
            # 输出投影
            self.output_projs.append(nn.Sequential(
                nn.Linear(dim, dim//2),
                nn.LayerNorm(dim//2),
                nn.GELU(),
                nn.Linear(dim//2, self.input_channels)
            ))
    
    def forward(self, x):
        """
        x: [B, C, H, W] 输入图像，其中C=14, H=W=32
        返回: 包含不同尺寸表示的列表，每个元素形状为 [B, size*size, C]
        """
        B, C, H, W = x.shape
        assert C == self.input_channels, f"输入通道数 {C} 与预期的 {self.input_channels} 不匹配"
        
        # 初始特征提取
        features = self.feature_extractor(x)
        
        outputs = []
        
        # 对每个输出尺寸进行处理
        for i, size in enumerate(self.output_sizes):
            # 特征转换
            transformed = self.feature_transforms[i](features)
            
            # 自适应池化到目标尺寸
            pooled = self.adaptive_pools[i](transformed)  # [B, dim, size, size]
            
            # 重塑为序列形式以输入Transformer
            dim = self.hidden_dims[i]
            seq = pooled.permute(0, 2, 3, 1).reshape(B, size*size, dim)  # [B, size*size, dim]
            
            # 应用Transformer
            transformed_seq = self.transformers[i](seq)  # [B, size*size, dim]
            
            # 投影回原始维度
            output_seq = self.output_projs[i](transformed_seq)  # [B, size*size, C]
            
            outputs.append(output_seq)
        
        return outputs  # 返回包含所有尺寸表示的列表


class Map_Transformer_residual_for8B_13scale(nn.Module):
    def __init__(self, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        
        # 定义每个输出的尺寸
        self.output_sizes = [2, 4, 8, 12, 16, 24, 32, 40, 48, 64, 80, 96, 128]
        
        # 隐藏维度范围，确保每个维度都能被对应的注意力头数整除
        self.hidden_dims = [
            64,     # 2x2 输出 (可被4整除)
            96,     # 4x4 输出 (可被4整除)
            192,    # 8x8 输出 (可被6整除)
            240,    # 12x12 输出 (可被6整除)
            384,    # 16x16 输出 (可被8整除)
            512,    # 24x24 输出 (可被8整除)
            640,    # 32x32 输出 (可被10整除)
            800,    # 40x40 输出 (可被10整除)
            960,    # 48x48 输出 (可被10整除)
            1024,   # 64x64 输出 (可被16整除)
            1152,   # 80x80 输出 (可被16整除)
            1280,   # 96x96 输出 (可被16整除)
            1536    # 128x128 输出 (可被16整除)
        ]
        
        # 输入通道数
        self.input_channels = 14
        
        # 特征提取器
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(self.input_channels, 64, kernel_size=3, padding=1),
            nn.LayerNorm([64, 32, 32]),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.LayerNorm([128, 32, 32]),
            nn.GELU(),
            nn.Conv2d(128, self.input_channels, kernel_size=3, padding=1),
            nn.LayerNorm([self.input_channels, 32, 32]),
            nn.GELU()
        )
        
        # 为每个输出尺寸创建处理模块
        self.feature_transforms = nn.ModuleList()
        self.adaptive_pools = nn.ModuleList()
        self.transformers = nn.ModuleList()
        self.output_projs = nn.ModuleList()
        
        for i, (size, dim) in enumerate(zip(self.output_sizes, self.hidden_dims)):
            # 特征转换
            self.feature_transforms.append(nn.Sequential(
                nn.Conv2d(self.input_channels, dim//2, kernel_size=3, padding=1),
                nn.LayerNorm([dim//2, 32, 32]),
                nn.GELU(),
                nn.Conv2d(dim//2, dim, kernel_size=3, padding=1),
                nn.LayerNorm([dim, 32, 32]),
                nn.GELU()
            ))
            
            # 自适应池化到目标尺寸
            self.adaptive_pools.append(nn.AdaptiveAvgPool2d((size, size)))
            
            # 根据特征图大小和维度调整Transformer配置
            if size <= 4:
                layers = 3 if size == 2 else 4
                heads = 4  # 64和96都能被4整除
            elif size <= 12:
                layers = 6
                heads = 6  # 192和240都能被6整除
            elif size <= 24:
                layers = 8
                heads = 8  # 384和512都能被8整除
            elif size <= 48:
                layers = 10
                heads = 10  # 640、800和960都能被10整除
            elif size <= 128:
                layers = 12 if size <= 80 else 14
                heads = 16  # 1024、1152、1280和1536都能被16整除
            
            # 创建Transformer层 - 确保每个维度都能被对应的头数整除
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=dim,
                nhead=heads,
                dim_feedforward=int(dim * mlp_ratio),
                dropout=dropout,
                batch_first=True
            )
            self.transformers.append(nn.TransformerEncoder(encoder_layer, num_layers=layers))
            
            # 输出投影
            self.output_projs.append(nn.Sequential(
                nn.Linear(dim, dim//2),
                nn.LayerNorm(dim//2),
                nn.GELU(),
                nn.Linear(dim//2, self.input_channels)
            ))
    
    def forward(self, x):
        """
        x: [B, C, H, W] 输入图像，其中C=14, H=W=32
        返回: 包含不同尺寸表示的列表，每个元素形状为 [B, size*size, C]
        """
        B, C, H, W = x.shape
        assert C == self.input_channels, f"输入通道数 {C} 与预期的 {self.input_channels} 不匹配"
        
        # 初始特征提取
        features = self.feature_extractor(x)
        
        outputs = []
        
        # 对每个输出尺寸进行处理
        for i, size in enumerate(self.output_sizes):
            # 特征转换
            transformed = self.feature_transforms[i](features)
            
            # 自适应池化到目标尺寸
            pooled = self.adaptive_pools[i](transformed)  # [B, dim, size, size]
            
            # 重塑为序列形式以输入Transformer
            dim = self.hidden_dims[i]
            seq = pooled.permute(0, 2, 3, 1).reshape(B, size*size, dim)  # [B, size*size, dim]
            
            # 应用Transformer
            transformed_seq = self.transformers[i](seq)  # [B, size*size, dim]
            
            # 投影回原始维度
            output_seq = self.output_projs[i](transformed_seq)  # [B, size*size, C]
            
            outputs.append(output_seq)
        
        return outputs  # 返回包含所有尺寸表示的列表


class AdaINModule(nn.Module):
    """
    Adaptive AdaIN：网络处理 hr_cond 输出逐像素的 scale/shift，对每个像素做调节。
    hr_cond 由用户自行提供。
    """
    def __init__(self, channels, hidden_dim=None, eps=1e-5):
        super().__init__()
        self.channels = channels
        self.eps = eps
        hidden_dim = hidden_dim or channels * 2
        # 逐像素网络：Conv 处理 hr_cond，输出每个位置的 scale 和 shift
        self.conv_net = nn.Sequential(
            nn.Conv2d(channels, hidden_dim, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_dim, channels * 2, 3, padding=1),
        )
        nn.init.zeros_(self.conv_net[-1].weight)
        nn.init.zeros_(self.conv_net[-1].bias)  # 零初始化：scale=0, shift=0，输出=content 无调节

    def forward(self, content, hr_cond):
        """
        Args:
            content: summed_codes [B, C, 1, H, W] - VAE 解码前的 latent
            hr_cond: [B, C, 1, H', W'] 或 [B, C, H', W'] - VAE 编码的参考图像 latent
        Returns:
            经逐像素 AdaIN 调节后的 content
        """
        B, C = content.shape[:2]
        # hr_cond 转为 2D: [B, C, H, W]
        if hr_cond.dim() == 5:
            hr_cond = hr_cond.squeeze(2)  # [B, C, H', W']
        # 逐像素网络输出 scale, shift（零初始化时均为 0，输出=content）
        scale_shift = self.conv_net(hr_cond)  # [B, 2*C, H', W']
        scale = scale_shift[:, :C]
        shift = scale_shift[:, C:]
        # 若 hr_cond 与 content 空间尺寸不同，插值到 content 的尺寸
        target_spatial = content.shape[-2:]  # (H, W)
        if scale.shape[2:] != target_spatial:
            scale = F.interpolate(scale, size=target_spatial, mode='bilinear', align_corners=False)
            shift = F.interpolate(shift, size=target_spatial, mode='bilinear', align_corners=False)
        # content 可能为 [B, C, 1, H, W]，scale/shift 为 [B, C, H, W]，需对齐
        if content.dim() == 5:
            scale = scale.unsqueeze(2)  # [B, C, 1, H, W]
            shift = shift.unsqueeze(2)

        # Instance norm on content
        content_flat = content.reshape(B, C, -1)
        mean_c = content_flat.mean(dim=2, keepdim=True).view(B, C, *([1] * (content.dim() - 2)))
        std_c = (content_flat.std(dim=2, keepdim=True) + self.eps).view(B, C, *([1] * (content.dim() - 2)))
        content_norm = (content - mean_c) / std_c
        # 逐像素 AdaIN 注入：output = content + scale*content_norm + shift，零初始化时 output=content
        return content + scale * content_norm + shift



class DeepCNNAdaINModule(nn.Module):
    """
    深层 CNN 版 Adaptive AdaIN：使用更深的卷积网络处理 hr_cond，
    通过堆叠残差块扩大感受野、增强条件映射能力。参数量可与 Transformer 版相当。
    支持多尺度：传入 num_scales 和 forward 的 scale_idx 可注入尺度条件。
    """
    def __init__(
        self,
        channels,
        hidden_dim=256,
        num_blocks=6,
        num_scales=None,
        eps=1e-5,
    ):
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.hidden_dim = hidden_dim
        self.num_scales = num_scales

        self.scale_embed = nn.Embedding(num_scales, hidden_dim) if (num_scales is not None and num_scales > 0) else None

        # 输入投影
        self.input_proj = nn.Sequential(
            nn.Conv2d(channels, hidden_dim, 3, padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(inplace=True),
        )

        # 残差块堆叠
        self.blocks = nn.ModuleList()
        for _ in range(num_blocks):
            self.blocks.append(_ResBlock(hidden_dim))

        # 输出头
        self.output_head = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_dim, channels * 2, 1),
        )
        nn.init.zeros_(self.output_head[-1].weight)
        nn.init.zeros_(self.output_head[-1].bias)

    def forward(self, content, hr_cond, scale_idx=None):
        B, C = content.shape[:2]
        if hr_cond.dim() == 5:
            hr_cond = hr_cond.squeeze(2)

        x = self.input_proj(hr_cond)
        if self.scale_embed is not None and scale_idx is not None:
            sidx = scale_idx if isinstance(scale_idx, torch.Tensor) else torch.tensor(scale_idx, device=x.device, dtype=torch.long)
            if sidx.dim() == 0:
                sidx = sidx.unsqueeze(0).expand(B)
            scale_emb = self.scale_embed(sidx)[:, :, None, None]
            x = x + scale_emb
        for block in self.blocks:
            x = block(x) + x
        scale_shift = self.output_head(x)

        scale = scale_shift[:, :C]
        shift = scale_shift[:, C:]

        target_spatial = content.shape[-2:]
        if scale.shape[2:] != target_spatial:
            scale = F.interpolate(scale, size=target_spatial, mode='bilinear', align_corners=False)
            shift = F.interpolate(shift, size=target_spatial, mode='bilinear', align_corners=False)

        if content.dim() == 5:
            scale = scale.unsqueeze(2)
            shift = shift.unsqueeze(2)

        content_flat = content.reshape(B, C, -1)
        mean_c = content_flat.mean(dim=2, keepdim=True).view(B, C, *([1] * (content.dim() - 2)))
        std_c = (content_flat.std(dim=2, keepdim=True) + self.eps).view(B, C, *([1] * (content.dim() - 2)))
        content_norm = (content - mean_c) / std_c
        return content + scale * content_norm + shift


class _ResBlock(nn.Module):
    """3x3 Conv + GroupNorm + SiLU 的残差块"""

    def __init__(self, dim):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, dim)
        self.conv2 = nn.Conv2d(dim, dim, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, dim)

    def forward(self, x):
        h = self.norm1(self.conv1(x))
        h = F.silu(h)
        h = self.norm2(self.conv2(h))
        return F.silu(h)


class TransformerAdaINModule(nn.Module):
    """
    Transformer 版 Adaptive AdaIN：使用 Vision Transformer 风格架构处理 hr_cond，
    通过自注意力建模全局条件依赖，输出逐像素的 scale/shift，实现更强的条件映射。
    支持多尺度：传入 num_scales 和 forward 的 scale_idx 可注入尺度条件。
    """
    def __init__(
        self,
        channels,
        hidden_dim=256,
        num_layers=6,
        num_heads=8,
        patch_size=2,
        mlp_ratio=4.0,
        dropout=0.0,
        num_scales=None,
        eps=1e-5,
    ):
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.patch_size = patch_size
        self.hidden_dim = hidden_dim
        self.num_scales = num_scales

        self.scale_embed = nn.Embedding(num_scales, hidden_dim) if (num_scales is not None and num_scales > 0) else None

        # Patch embedding: [B, C, H, W] -> [B, num_patches, hidden_dim]
        self.patch_embed = nn.Sequential(
            nn.Conv2d(channels, hidden_dim, kernel_size=patch_size, stride=patch_size),
            nn.LayerNorm([hidden_dim]),
            nn.GELU(),
        )

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=int(hidden_dim * mlp_ratio),
            dropout=dropout,
            activation='gelu',
            norm_first=True,  # Pre-LN 更稳定
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 输出头：从 patch 级特征上采样并预测 scale/shift
        self.output_head = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, channels * 2, 1),
        )
        nn.init.zeros_(self.output_head[-1].weight)
        nn.init.zeros_(self.output_head[-1].bias)

    @staticmethod
    def _sinusoidal_pos_embed(seq_len, dim, device):
        """生成正弦位置编码 [1, seq_len, dim]"""
        position = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(1)
        half_dim = dim // 2
        div_term = torch.exp(torch.arange(half_dim, device=device, dtype=torch.float32) * (-torch.log(torch.tensor(10000.0)) / dim))
        pe = torch.zeros(1, seq_len, dim, device=device)
        pe[0, :, :half_dim] = torch.sin(position * div_term)
        pe[0, :, half_dim : 2 * half_dim] = torch.cos(position * div_term)
        return pe

    def forward(self, content, hr_cond, scale_idx=None):
        """
        Args:
            content: [B, C, 1, H, W] 或 [B, C, H, W] - VAE 解码前的 latent
            hr_cond: [B, C, 1, H', W'] 或 [B, C, H', W'] - VAE 编码的参考图像 latent
            scale_idx: 尺度索引 [B] 或 int，用于多尺度条件，None 则不注入
        Returns:
            经逐像素 AdaIN 调节后的 content
        """
        B, C = content.shape[:2]
        if hr_cond.dim() == 5:
            hr_cond = hr_cond.squeeze(2)

        # Patch embedding
        x = self.patch_embed(hr_cond)  # [B, hidden_dim, H', W']
        if self.scale_embed is not None and scale_idx is not None:
            sidx = scale_idx if isinstance(scale_idx, torch.Tensor) else torch.tensor(scale_idx, device=x.device, dtype=torch.long)
            if sidx.dim() == 0:
                sidx = sidx.unsqueeze(0).expand(B)
            scale_emb = self.scale_embed(sidx)[:, :, None, None]
            x = x + scale_emb
        Hp, Wp = x.shape[2], x.shape[3]
        num_patches = Hp * Wp

        # Flatten to sequence: [B, num_patches, hidden_dim]
        x = x.flatten(2).permute(0, 2, 1)

        # 添加 [CLS] token 聚合全局信息
        cls_token = x.mean(dim=1, keepdim=True)  # [B, 1, hidden_dim]
        x = torch.cat([cls_token, x], dim=1)  # [B, 1+num_patches, hidden_dim]

        # 正弦位置编码
        pos_embed = self._sinusoidal_pos_embed(num_patches + 1, self.hidden_dim, x.device)
        x = x + pos_embed

        # Transformer
        x = self.transformer(x)  # [B, 1+num_patches, hidden_dim]

        # 去掉 cls，只保留 patch tokens
        x = x[:, 1:, :]  # [B, num_patches, hidden_dim]

        # Reshape 回空间: [B, hidden_dim, Hp, Wp]
        x = x.permute(0, 2, 1).reshape(B, self.hidden_dim, Hp, Wp)

        # 上采样到 hr_cond 原始空间尺寸，再通过 head 输出 scale/shift
        target_h, target_w = hr_cond.shape[2], hr_cond.shape[3]
        if x.shape[2:] != (target_h, target_w):
            x = F.interpolate(x, size=(target_h, target_w), mode='bilinear', align_corners=False)

        scale_shift = self.output_head(x)  # [B, 2*C, H', W']
        scale = scale_shift[:, :C]
        shift = scale_shift[:, C:]

        # 若与 content 空间尺寸不同，插值
        target_spatial = content.shape[-2:]
        if scale.shape[2:] != target_spatial:
            scale = F.interpolate(scale, size=target_spatial, mode='bilinear', align_corners=False)
            shift = F.interpolate(shift, size=target_spatial, mode='bilinear', align_corners=False)

        if content.dim() == 5:
            scale = scale.unsqueeze(2)
            shift = shift.unsqueeze(2)

        # Instance norm + AdaIN
        content_flat = content.reshape(B, C, -1)
        mean_c = content_flat.mean(dim=2, keepdim=True).view(B, C, *([1] * (content.dim() - 2)))
        std_c = (content_flat.std(dim=2, keepdim=True) + self.eps).view(B, C, *([1] * (content.dim() - 2)))
        content_norm = (content - mean_c) / std_c
        return content + scale * content_norm + shift




class Infinity(nn.Module):
    def __init__(
        self, vae_local,
        text_channels=0, text_maxlen=0,     # text-cond generation
        selecting_idx=None,                 # class-cond generation
        embed_dim=1024, depth=16, num_heads=16, mlp_ratio=4.,   # model's architecture
        drop_rate=0., drop_path_rate=0.,    # drop out and drop path
        norm_eps=1e-6, rms_norm=False,      # norm layer
        shared_aln=False, head_aln=True,    # adaptive norm
        cond_drop_rate=0.1,                 # for classifier-free guidance
        rand_uncond=False,
        cross_attn_layer_scale=-1., nm0=False, tau=1, cos_attn=True, swiglu=False,
        raw_scale_schedule=(1, 2, 3, 4, 5, 6, 8, 10, 13, 16),
        head_depth=1,
        top_p=0.0, top_k=0.0,
        customized_flash_attn=False, fused_mlp=False, fused_norm=False,
        block_chunks=1, #train的时候8bc8 c是这里
        checkpointing=None,
        pad_to_multiplier=0,
        use_flex_attn=False,
        batch_size=2,
        add_lvl_embeding_only_first_block=1,
        use_bit_label=1,
        rope2d_each_sa_layer=0,
        rope2d_normalized_by_hw=0,
        pn=None,
        train_h_div_w_list=None,
        video_frames=1,
        always_training_scales=20,
        apply_spatial_patchify = 0,
        inference_mode=False,
        adjust_type='',
    ):
        
        # set hyperparameters
        self.C = embed_dim
        self.inference_mode = inference_mode
        self.apply_spatial_patchify = apply_spatial_patchify
        if self.apply_spatial_patchify:
            self.d_vae = vae_local.embed_dim * 4
        else:
            self.d_vae = vae_local.embed_dim
        self.use_bit_label = use_bit_label
        self.codebook_dim = self.d_vae
        self.V = (self.codebook_dim * 2) if self.use_bit_label else vae_local.vocab_size
        self.bit_mask = vae_local.quantizer.lfq.mask if self.use_bit_label else None
        self.Ct5 = text_channels
        self.depth = depth
        self.num_heads = num_heads
        self.batch_size = batch_size
        self.mlp_ratio = mlp_ratio
        self.cond_drop_rate = cond_drop_rate
        self.norm_eps = norm_eps
        self.prog_si = -1
        self.pn = pn
        self.train_h_div_w_list = train_h_div_w_list if train_h_div_w_list else h_div_w_templates
        self.video_frames = video_frames
        self.always_training_scales = always_training_scales

        
        assert add_lvl_embeding_only_first_block in [0,1]
        self.add_lvl_embeding_only_first_block = add_lvl_embeding_only_first_block
        assert rope2d_each_sa_layer in [0,1]
        self.rope2d_each_sa_layer = rope2d_each_sa_layer
        self.rope2d_normalized_by_hw = rope2d_normalized_by_hw
        print(f'self.codebook_dim: {self.codebook_dim}, self.add_lvl_embeding_only_first_block: {self.add_lvl_embeding_only_first_block}, \
            self.use_bit_label: {self.use_bit_label}, self.rope2d_each_sa_layer: {rope2d_each_sa_layer}, self.rope2d_normalized_by_hw: {self.rope2d_normalized_by_hw}')
        head_up_method = ''
        word_patch_size = 1 if head_up_method in {'', 'no'} else 2
        if word_patch_size > 1:
            assert all(raw_pn % word_patch_size == 0 for raw_pn in raw_scale_schedule), f'raw_scale_schedule={raw_scale_schedule}, not compatible with word_patch_size={word_patch_size}'
        
        self.checkpointing = checkpointing
        self.pad_to_multiplier = max(1, pad_to_multiplier)
        
        customized_kernel_installed = any('Infinity' in arg_name for arg_name in flash_attn_func.__code__.co_varnames)
        self.customized_flash_attn = customized_flash_attn and customized_kernel_installed
        if customized_flash_attn and not customized_kernel_installed:
            import inspect, warnings
            file_path = inspect.getsourcefile(flash_attn_func)
            line_number = inspect.getsourcelines(flash_attn_func)[1]
            info = (
                f'>>>>>> Customized FlashAttention2 is not installed or compiled, but specified in args by --flash=1. Set customized_flash_attn = False. <<<<<<\n'
                f'>>>>>> `flash_attn_func` is in [line {line_number}] [file {file_path}] <<<<<<\n'
                f'>>>>>> {flash_attn_func.__code__.co_varnames=} <<<<<<\n'
            )
            warnings.warn(info, ImportWarning)
            print(info, flush=True)
        
        self.raw_scale_schedule = raw_scale_schedule    # 'raw' means before any patchifying
        self.first_l = 1
        # solve top-p top-k sampling hyperparameters
        self.top_p, self.top_k = max(min(top_p, 1), 0), (round(top_k * self.V) if 0 < top_k < 1 else round(top_k))
        if self.top_p < 1e-5: self.top_p = 0
        if self.top_k >= self.V or self.top_k <= 0: self.top_k = 0
        
        t = torch.zeros(dist.get_world_size(), device=dist.get_device())
        t[dist.get_rank()] = float(flash_fused_op_installed)
        dist.barrier()
        dist.allreduce(t)
        assert round(t.sum().item()) in {0, dist.get_world_size()}, f'flash_fused_op_installed: {t}'
        
        super().__init__()
        
        if adjust_type =='adjust_last_sum':
            self.adjust_network = DeepCNNAdaINModule(channels=14, num_scales=1)
        elif adjust_type =='adjust_last_6':
            self.adjust_network = DeepCNNAdaINModule(channels=14, num_scales=6)
        elif adjust_type =='adjust_last_sum_small':
            self.adjust_network = AdaINModule(channels=14)
        elif adjust_type =='adjust_last_6_beforeinf':
            self.adjust_network = DeepCNNAdaINModule(channels=14, num_scales=6)
        elif adjust_type =='adjust_last_7_beforeinf':
            self.adjust_network = DeepCNNAdaINModule(channels=14, num_scales=7)
        else:
            pass

        self.rng = torch.Generator(device=dist.get_device())
        self.maybe_record_function = nullcontext
        self.text_maxlen = text_maxlen
        self.t2i = text_channels != 0
        
        # [inp & position embedding]
        init_std = math.sqrt(1 / self.C / 3)
        self.norm0_cond = nn.Identity()
        if self.t2i:
            self.selecting_idx = None
            self.num_classes = 0
            self.D = self.C
            
            cfg_uncond = torch.empty(self.text_maxlen, self.Ct5)
            rng = torch.Generator(device='cpu')
            rng.manual_seed(0)
            torch.nn.init.trunc_normal_(cfg_uncond, std=1.2, generator=rng)
            cfg_uncond /= self.Ct5 ** 0.5
            if rand_uncond:
                self.register_buffer('cfg_uncond', cfg_uncond)
            else:
                self.cfg_uncond = nn.Parameter(cfg_uncond)
            
            self.text_norm = FastRMSNorm(self.Ct5, elementwise_affine=True, eps=norm_eps)
            self.text_proj_for_sos = TextAttentivePool(self.Ct5, self.D)
            self.text_proj_for_ca = nn.Sequential(
                nn.Linear(self.Ct5, self.D),
                nn.GELU(approximate='tanh'),
                nn.Linear(self.D, self.D),
            )
        else:   # class-label cond
            if selecting_idx is None:
                num_classes = 1000
                print(f'======= WARNING: selecting_idx not specified, set to 1/{num_classes} @ {dist.get_device()} =======')
                selecting_idx = torch.full((1, num_classes), fill_value=1/num_classes, dtype=torch.float32, device=dist.get_device())
            self.selecting_idx = selecting_idx
            self.num_classes = selecting_idx.shape[-1]
            self.D = self.C
            self.class_emb = nn.Embedding(self.num_classes + 1, self.C)
            nn.init.trunc_normal_(self.class_emb.weight.data, mean=0, std=init_std)
        
        self.pos_start = nn.Parameter(torch.empty(1, self.first_l, self.C))
        nn.init.trunc_normal_(self.pos_start.data, mean=0, std=init_std)
        if self.rope2d_each_sa_layer:
            rope2d_freqs_grid = precompute_rope2d_freqs_grid(dim=self.C//self.num_heads, dynamic_resolution_h_w=dynamic_resolution_h_w, pad_to_multiplier=self.pad_to_multiplier, rope2d_normalized_by_hw=self.rope2d_normalized_by_hw)
            self.rope2d_freqs_grid = rope2d_freqs_grid
        else:
            raise ValueError(f'self.rope2d_each_sa_layer={self.rope2d_each_sa_layer} not implemented')
        self.lvl_embed = nn.Embedding(15, self.C)
        nn.init.trunc_normal_(self.lvl_embed.weight.data, mean=0, std=init_std)
        
        # [input layers] input norm && input embedding
        norm_layer = partial(FastRMSNorm if rms_norm else nn.LayerNorm, eps=norm_eps)
        self.norm0_ve = norm_layer(self.d_vae) if nm0 else nn.Identity()
        self.word_embed = nn.Linear(self.d_vae, self.C)
        
        # [shared adaptive layernorm mapping network]
        self.shared_ada_lin = nn.Sequential(nn.SiLU(inplace=False), SharedAdaLin(self.D, 6*self.C)) if shared_aln else nn.Identity()
        
        # fused norm
        if fused_norm:
            fused_norm_func = fused_ada_rms_norm if rms_norm else fused_ada_layer_norm
            if fused_norm_func is not None: # pre-compile
                B = 2
                x = torch.randn(B, 1, self.C).requires_grad_(True)
                scale = torch.randn(B, 1, self.C).mul_(0.01).requires_grad_(True)
                shift = torch.randn(B, 1, self.C).mul_(0.01).requires_grad_(True)
                # fused_norm_func(C=self.C, eps=self.norm_eps, x=x, scale=scale, shift=shift).mean().backward()
                del B, x, scale, shift
        else:
            fused_norm_func = None
        if self.apply_spatial_patchify == 1:
            self.map_transformer = Map_Transformer_residual_for8B()
            #self.map_transformer_13 = Map_Transformer_residual_for8B_13scale()
        else:
            self.map_transformer = Map_Transformer_residual()
        #self.map_transformer = Map_Transformer()
        # [backbone and head]
        self.use_flex_attn = use_flex_attn
        self.attn_fn_compile_dict = {}
        self.batch_size = batch_size
        if self.use_flex_attn:
            self.attn_fn_compile_dict = self.compile_flex_attn()

        self.drop_path_rate = drop_path_rate
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # dpr means drop path rate (linearly increasing)
        self.unregistered_blocks = []
        for block_idx in range(depth):
            block = (CrossAttnBlock if self.t2i else SelfAttnBlock)(
                embed_dim=self.C, kv_dim=self.D, cross_attn_layer_scale=cross_attn_layer_scale, cond_dim=self.D, act=True, shared_aln=shared_aln, norm_layer=norm_layer,
                num_heads=num_heads, mlp_ratio=mlp_ratio, drop=drop_rate, drop_path=dpr[block_idx], tau=tau, cos_attn=cos_attn,
                swiglu=swiglu, customized_flash_attn=self.customized_flash_attn, fused_mlp=fused_mlp, fused_norm_func=fused_norm_func,
                checkpointing_sa_only=self.checkpointing == 'self-attn',
                use_flex_attn=use_flex_attn, batch_size=batch_size, pad_to_multiplier=pad_to_multiplier, rope2d_normalized_by_hw=rope2d_normalized_by_hw,
            )
            self.unregistered_blocks.append(block)
        
        # [head]
        V = self.V
        if head_aln:
            self.head_nm = AdaLNBeforeHead(self.C, self.D, act=True, norm_layer=norm_layer, fused_norm_func=fused_norm_func)
            self.head = nn.Linear(self.C, V) if head_depth == 1 else nn.Sequential(nn.Linear(self.C, self.C, bias=True), nn.GELU(approximate='tanh'), nn.Linear(self.C, V))
        else:
            self.head_nm = MultiInpIdentity()
            self.head = nn.Sequential(norm_layer(self.C), nn.Linear(self.C, V)) if head_depth == 1 else nn.Sequential(norm_layer(self.C), nn.Linear(self.C, self.C, bias=True), nn.GELU(approximate='tanh'), nn.Linear(self.C, V))
        
        self.num_block_chunks = block_chunks or 1
        self.num_blocks_in_a_chunk = depth // block_chunks
        print(f"{self.num_blocks_in_a_chunk=}, {depth=}, {block_chunks=}")
        assert self.num_blocks_in_a_chunk * block_chunks == depth
        if self.num_block_chunks == 1:
            self.blocks = nn.ModuleList(self.unregistered_blocks)
        else:
            self.block_chunks = nn.ModuleList()
            for i in range(self.num_block_chunks):
                self.block_chunks.append(MultipleLayers(self.unregistered_blocks, self.num_blocks_in_a_chunk, i*self.num_blocks_in_a_chunk))
        print(
            f'\n[constructor]  ==== customized_flash_attn={self.customized_flash_attn} (using_flash={sum((b.sa.using_flash if self.t2i else b.attn.using_flash) for b in self.unregistered_blocks)}/{self.depth}), fused_mlp={fused_mlp} (fused_mlp={sum(b.ffn.fused_mlp_func is not None for b in self.unregistered_blocks)}/{self.depth}) ==== \n'
            f'    [Infinity config ] embed_dim={embed_dim}, num_heads={num_heads}, depth={depth}, mlp_ratio={mlp_ratio}, swiglu={swiglu} num_blocks_in_a_chunk={self.num_blocks_in_a_chunk}\n'
            f'    [drop ratios] drop_rate={drop_rate}, drop_path_rate={drop_path_rate:g} ({torch.linspace(0, drop_path_rate, depth)})',
            end='\n\n', flush=True
        )
    
    def compile_flex_attn(self):
        attn_fn_compile_dict = {}
        for h_div_w in self.train_h_div_w_list:
            h_div_w_template = h_div_w_templates[np.argmin(np.abs(float(h_div_w) - h_div_w_templates))]
            full_scale_schedule = dynamic_resolution_h_w[h_div_w_template][self.pn]['scales']
            if self.inference_mode:
                apply_flex_attn_scales = list(range(1, 1+len(full_scale_schedule)))
                mask_type = "infinity_infer_mask_with_kv_cache"
                auto_padding = True
            else:
                mask_type = 'var'
                auto_padding = False
                apply_flex_attn_scales = [min(self.always_training_scales, len(full_scale_schedule))]
            for scales_num in apply_flex_attn_scales:
                print(f'====== apply flex attn hdivw: {h_div_w} scales: {scales_num} ======')
                scale_schedule = full_scale_schedule[:scales_num]
                scale_schedule = [ (min(t, self.video_frames//4+1), h, w) for (t,h, w) in scale_schedule]
                patchs_nums_tuple = tuple(scale_schedule)
                SEQ_L = sum( pt * ph * pw for pt, ph, pw in patchs_nums_tuple)
                aligned_L = SEQ_L+ (self.pad_to_multiplier - SEQ_L % self.pad_to_multiplier) if SEQ_L % self.pad_to_multiplier != 0 else SEQ_L
                attn_fn = FlexAttn(block_scales = patchs_nums_tuple,
                                        mask_type = mask_type,
                                        B = self.batch_size, 
                                        H = self.num_heads,
                                        L = aligned_L,
                                        auto_padding=auto_padding)
                attn_fn_compile_dict[patchs_nums_tuple] = attn_fn

            if self.video_frames > 1: # append image attn_fn when self.video_frames > 1 (namely videos)
                scale_schedule = [ (1, h, w) for (t,h, w) in scale_schedule]
                patchs_nums_tuple = tuple(scale_schedule)
                SEQ_L = sum( pt * ph * pw for pt, ph, pw in patchs_nums_tuple)
                aligned_L = SEQ_L+ (self.pad_to_multiplier - SEQ_L % self.pad_to_multiplier) if SEQ_L % self.pad_to_multiplier != 0 else SEQ_L
                attn_fn = FlexAttn(block_scales = patchs_nums_tuple,
                                        mask_type = mask_type,
                                        B = self.batch_size, 
                                        H = self.num_heads,
                                        L = aligned_L)
                attn_fn_compile_dict[patchs_nums_tuple] = attn_fn
            return attn_fn_compile_dict
        
    def get_logits(self, h: torch.Tensor, cond_BD: Optional[torch.Tensor]):
        """
        :param h: hidden_state, shaped (B or batch_size, L or seq_len, C or hidden_dim)
        :param cond_BD: shaped (B or batch_size, D or cond_dim)
        :param tau: temperature
        :return: logits, shaped (B or batch_size, V or vocabulary_size)
        """
        with torch.amp.autocast('cuda', enabled=False):
            return self.head(self.head_nm(h.float(), cond_BD.float()))

    def add_lvl_embeding(self, feature, scale_ind, scale_schedule, need_to_pad=0):
        bs, seq_len, c = feature.shape
        patch_t, patch_h, patch_w = scale_schedule[scale_ind]
        t_mul_h_mul_w = patch_t * patch_h * patch_w
        assert t_mul_h_mul_w + need_to_pad == seq_len
        feature[:, :t_mul_h_mul_w] += self.lvl_embed(scale_ind*torch.ones((bs, t_mul_h_mul_w),dtype=torch.int).to(feature.device))
        return feature
    
    def add_lvl_embeding_for_x_BLC(self, x_BLC, scale_schedule, need_to_pad=0):
        ptr = 0
        x_BLC_list = []
        for scale_ind, patch_t_h_w in enumerate(scale_schedule):
            scale_seq_len = np.array(patch_t_h_w).prod()
            x_BLC_this_scale = x_BLC[:,ptr:ptr+scale_seq_len] # shape: [bs, patch_h*patch_w, c]
            ptr += scale_seq_len
            x_BLC_this_scale = self.add_lvl_embeding(x_BLC_this_scale, scale_ind, scale_schedule)
            x_BLC_list.append(x_BLC_this_scale)
        assert x_BLC.shape[1] == (ptr + need_to_pad), f'{x_BLC.shape[1]} != {ptr} + {need_to_pad}'
        x_BLC_list.append(x_BLC[:,ptr:])
        x_BLC = torch.cat(x_BLC_list, dim=1)
        return x_BLC


    def forward(self, label_B_or_BLT: Union[torch.LongTensor, Tuple[torch.FloatTensor, torch.IntTensor, int]], x_BLC_wo_prefix: torch.Tensor, x_BLC_wo_prefix_replace: torch.Tensor, scale_schedule: List[Tuple[int]], typp='',
        cfg_infer=False,summed_codes='',hr_cond='',scale_idx='',
        **kwargs,
    ) -> Union[torch.Tensor, List[torch.Tensor]]:  # returns logits_BLV

        if typp =='adjust':
            summed_codes = self.adjust_network(summed_codes, hr_cond,scale_idx)
            return summed_codes
        if typp =='map':
            x_BLC_wo_prefix_replace = x_BLC_wo_prefix_replace.float()
            #x = self.map_transformer_13(x_BLC_wo_prefix_replace)
            x = self.map_transformer(x_BLC_wo_prefix_replace)
            return x
        if typp =='gpt':
                    
            """
            label_B_or_BLT: label_B or (kv_compact, cu_seqlens_k, max_seqlen_k)
            :return: logits BLV, V is vocab_size
            """
            if cfg_infer:
                return self.autoregressive_infer_cfg(label_B_or_BLT=label_B_or_BLT, scale_schedule=scale_schedule, **kwargs)
            
            x_BLC_wo_prefix = x_BLC_wo_prefix.float()       # input should be float32
            B = x_BLC_wo_prefix.shape[0]

            # [1. get input sequence x_BLC]
            with torch.amp.autocast('cuda', enabled=False):
                kv_compact, lens, cu_seqlens_k, max_seqlen_k = label_B_or_BLT
                # drop cond
                total = 0
                for le in lens:
                    if random.random() < self.cond_drop_rate:
                        kv_compact[total:total+le] = self.cfg_uncond[:le]
                    total += le
                must_on_graph = self.cfg_uncond[0, 0] * 0
                kv_compact = self.text_norm(kv_compact).contiguous()
                sos = cond_BD = self.text_proj_for_sos((kv_compact, cu_seqlens_k, max_seqlen_k)).float().contiguous()    # cond_BD should be float32
                kv_compact = self.text_proj_for_ca(kv_compact).contiguous()
                kv_compact[0, 0] += must_on_graph
                ca_kv = kv_compact, cu_seqlens_k, max_seqlen_k
                
                cond_BD_or_gss = self.shared_ada_lin(cond_BD).contiguous()  # gss: gamma, scale, shift; cond_BD_or_gss should be float32
                
                sos = sos.unsqueeze(1).expand(B, 1, -1) + self.pos_start.expand(B, 1, -1)
                
                x_BLC = torch.cat((sos, self.word_embed(self.norm0_ve(x_BLC_wo_prefix))), dim=1)

                #x_BLC = self.word_embed(self.norm0_ve(x_BLC_wo_prefix))

                # [1.1. pad the seqlen dim]
                l_end = x_BLC.shape[1]
                need_to_pad = (l_end + self.pad_to_multiplier - 1) // self.pad_to_multiplier * self.pad_to_multiplier - l_end # 0
                
                if self.customized_flash_attn:
                    Infinity_visible_kvlen = self.Infinity_visible_kvlen[:l_end]
                    Infinity_invisible_qlen = self.Infinity_invisible_qlen[:l_end]
                    attn_bias_or_two_vector = (Infinity_visible_kvlen, Infinity_invisible_qlen)
                    # todo: solve need_to_pad here
                elif self.use_flex_attn:
                    if need_to_pad:
                        x_BLC = F.pad(x_BLC, (0, 0, 0, need_to_pad))
                    assert x_BLC.shape[-1] % 128 == 0, 'x_BLC.shape[-1] % 128 != 0'
                    attn_bias_or_two_vector = None
                else:
                    d: torch.Tensor = torch.cat([torch.full((pn[0]*pn[1]*pn[2],), i) for i, pn in enumerate(scale_schedule)]).view(1, l_end, 1)
                    dT = d.transpose(1, 2)    # dT: 11L
                    attn_bias_for_masking = torch.where(d >= dT, 0., -torch.inf).reshape(1, 1, l_end, l_end)
                    attn_bias = attn_bias_for_masking[:, :, :l_end, :l_end].contiguous()   # attn_bias: 11LL
                    if need_to_pad:
                        attn_bias = F.pad(attn_bias, (0, need_to_pad, 0, need_to_pad), value=-torch.inf)
                        attn_bias[0, 0, l_end:, 0] = 0
                        x_BLC = F.pad(x_BLC, (0, 0, 0, need_to_pad))
                    attn_bias_or_two_vector = attn_bias.type_as(x_BLC).to(x_BLC.device)
            
            if self.use_flex_attn:
                attn_fn = self.attn_fn_compile_dict[tuple(scale_schedule)]
            else:
                attn_fn = None

            # [2. block loop]
            SelfAttnBlock.forward, CrossAttnBlock.forward
            checkpointing_full_block = self.checkpointing == 'full-block' and self.training
            if self.num_block_chunks == 1:
                for i, b in enumerate(self.blocks):
                    if self.add_lvl_embeding_only_first_block and i == 0:
                        x_BLC = self.add_lvl_embeding_for_x_BLC(x_BLC, scale_schedule, need_to_pad)
                    if not self.add_lvl_embeding_only_first_block:
                        x_BLC = self.add_lvl_embeding_for_x_BLC(x_BLC, scale_schedule, need_to_pad)
                    if checkpointing_full_block:
                        x_BLC = torch.utils.checkpoint.checkpoint(b, x_BLC, cond_BD_or_gss, ca_kv, attn_bias_or_two_vector, attn_fn, scale_schedule, self.rope2d_freqs_grid, use_reentrant=False)
                    else:
                        x_BLC = b(x=x_BLC, cond_BD=cond_BD_or_gss, ca_kv=ca_kv, attn_bias_or_two_vector=attn_bias_or_two_vector, attn_fn=attn_fn, scale_schedule=scale_schedule, rope2d_freqs_grid=self.rope2d_freqs_grid)
            else:
                for i, chunk in enumerate(self.block_chunks): # this path
                    if self.add_lvl_embeding_only_first_block and i == 0:
                        x_BLC = self.add_lvl_embeding_for_x_BLC(x_BLC, scale_schedule, need_to_pad)
                    if not self.add_lvl_embeding_only_first_block:
                        x_BLC = self.add_lvl_embeding_for_x_BLC(x_BLC, scale_schedule, need_to_pad)
                    x_BLC = chunk(x=x_BLC, cond_BD=cond_BD_or_gss, ca_kv=ca_kv, attn_bias_or_two_vector=attn_bias_or_two_vector, attn_fn=attn_fn, scale_schedule=scale_schedule, checkpointing_full_block=checkpointing_full_block, rope2d_freqs_grid=self.rope2d_freqs_grid)

            # [3. unpad the seqlen dim, and then get logits]
            return self.get_logits(x_BLC[:, :l_end], cond_BD)    # return logits BLV, V is vocab_size


    def sample_with_top_k_top_p_with_grad(self, logits_BlV: torch.Tensor, top_k: int = 0, top_p: float = 0.0, rng=None, num_samples=1, temperature=1.0, hard=False) -> torch.Tensor:
        B, l, V = logits_BlV.shape
        
        # 创建logits的副本，保持梯度
        logits = logits_BlV.clone()
        
        if top_k > 0:
            top_k = min(top_k, V)
            topk_values, _ = logits.topk(top_k, largest=True, sorted=False, dim=-1)
            threshold = topk_values.amin(dim=-1, keepdim=True)
            mask = logits < threshold
            logits = logits.masked_fill(mask, -torch.inf)
        
        if top_p > 0:
            sorted_logits, sorted_idx = logits.sort(dim=-1, descending=False)
            probs = sorted_logits.softmax(dim=-1)
            cumsum_probs = probs.cumsum(dim=-1)
            mask = cumsum_probs <= (1 - top_p)
            mask[..., -1:] = False
            mask = mask.scatter(sorted_idx.ndim - 1, sorted_idx, mask)
            logits = logits.masked_fill(mask, -torch.inf)
        
        # 使用Gumbel-Softmax
        if rng is not None:
            torch.manual_seed(rng.initial_seed())
        
        # 添加Gumbel噪声
        gumbel_noise = -torch.empty_like(logits).exponential_().log()
        gumbel_logits = (logits + gumbel_noise) / temperature
        
        # 计算softmax
        probs = gumbel_logits.softmax(dim=-1)
        
        if hard:
            # Straight-Through Gumbel-Softmax
            y_hard = torch.zeros_like(probs).scatter_(-1, probs.argmax(dim=-1, keepdim=True), 1.0)
            y = (y_hard - probs).detach() + probs
        else:
            y = probs
        
        # 获取采样结果
        if hard:
            # 如果是hard模式，使用argmax的结果
            samples = y.argmax(dim=-1)
        else:
            # 在soft模式下，我们使用加权和来保持梯度
            # 创建一个索引张量 [0, 1, 2, ..., V-1]
            indices = torch.arange(V, device=logits.device)
            # 计算加权和，保持梯度
            samples = torch.sum(y * indices, dim=-1)
        
        # 调整输出维度以匹配原始函数
        if num_samples > 1:
            samples = samples.unsqueeze(-1).expand(-1, -1, num_samples)
        
        return samples

    def transform(self,pil_img, tgt_h, tgt_w):
        width, height = pil_img.size
        if width / height <= tgt_w / tgt_h:
            resized_width = tgt_w
            resized_height = int(tgt_w / (width / height))
        else:
            resized_height = tgt_h
            resized_width = int((width / height) * tgt_h)
        #pil_img = pil_img.resize((resized_width, resized_height), resample=PImage.LANCZOS)
        # crop the center out
        arr = np.array(pil_img)
        crop_y = (arr.shape[0] - tgt_h) // 2
        crop_x = (arr.shape[1] - tgt_w) // 2
        im = to_tensor(arr[crop_y: crop_y + tgt_h, crop_x: crop_x + tgt_w])
        # print(f'im size {im.shape}')
        return im.add(im).add_(-1)


    def pad_image_to_256(self,image):
        """
        将512x512的图像扩展为1024x1024，四周补黑边
        
        Args:
            image: PIL Image对象，尺寸为512x512
            
        Returns:
            PIL Image对象，尺寸为1024x1024
        """
        print('image.size')
        print(image.size)
        if image.size != (128, 128):
            raise ValueError("输入图像必须是128像素")
        
        # 创建1024x1024的黑色背景
        padded_image = Image.new('RGB', (256, 256), (0, 0, 0))
        
        # 计算居中位置
        x_offset = (256 - 128) // 2
        y_offset = (256 - 128) // 2
        
        # 将原图像粘贴到中心位置
        padded_image.paste(image, (x_offset, y_offset))
        
        return padded_image



    def autoregressive_infer_cfg(
        self,
        vae=None,
        scale_schedule=None,
        label_B_or_BLT=None,
        B=1, negative_label_B_or_BLT=None, force_gt_Bhw=None,
        g_seed=None, cfg_list=[], tau_list=[], cfg_sc=3, top_k=0, top_p=0.0,
        returns_vemb=0, ratio_Bl1=None, gumbel=0, norm_cfg=False,
        cfg_exp_k: float=0.0, cfg_insertion_layer=[-5],
        vae_type=0, softmax_merge_topk=-1, ret_img=False,
        trunk_scale=0,
        gt_leak=0, gt_ls_Bl=None,
        inference_mode=False,
        save_img_path=None,
        sampling_per_bits=1,
        img_path=1,
        adjust_type=0,
        which_cond=0,
    ):   # returns List[idx_Bl]
        if g_seed is None: rng = None
        else: self.rng.manual_seed(g_seed); rng = self.rng
        #tau_list=[0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.5,0.6,0.7,0.8,0.9,1]
        #tau_list=[0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.5,0.6,1]
        assert len(cfg_list) >= len(scale_schedule)
        assert len(tau_list) >= len(scale_schedule)

        # scale_schedule is used by infinity, vae_scale_schedule is used by vae if there exists a spatial patchify, 
        # we need to convert scale_schedule to vae_scale_schedule by multiply 2 to h and w
        if self.apply_spatial_patchify:
            vae_scale_schedule = [(pt, 2*ph, 2*pw) for pt, ph, pw in scale_schedule]
        else:
            vae_scale_schedule = scale_schedule
        
        kv_compact, lens, cu_seqlens_k, max_seqlen_k = label_B_or_BLT
        if any(np.array(cfg_list) != 1):
            bs = 2*B
            if not negative_label_B_or_BLT:
                kv_compact_un = kv_compact.clone()
                total = 0
                for le in lens:
                    kv_compact_un[total:total+le] = (self.cfg_uncond)[:le]
                    total += le
                kv_compact = torch.cat((kv_compact, kv_compact_un), dim=0)
                cu_seqlens_k = torch.cat((cu_seqlens_k, cu_seqlens_k[1:]+cu_seqlens_k[-1]), dim=0)
            else:
                kv_compact_un, lens_un, cu_seqlens_k_un, max_seqlen_k_un = negative_label_B_or_BLT
                kv_compact = torch.cat((kv_compact, kv_compact_un), dim=0)
                cu_seqlens_k = torch.cat((cu_seqlens_k, cu_seqlens_k_un[1:]+cu_seqlens_k[-1]), dim=0)
                max_seqlen_k = max(max_seqlen_k, max_seqlen_k_un)
        else:
            bs = B
        kv_compact = self.text_norm(kv_compact)
        sos = cond_BD = self.text_proj_for_sos((kv_compact, cu_seqlens_k, max_seqlen_k)) # sos shape: [2, 4096]
        kv_compact = self.text_proj_for_ca(kv_compact) # kv_compact shape: [304, 4096]
        ca_kv = kv_compact, cu_seqlens_k, max_seqlen_k
        last_stage = sos.unsqueeze(1).expand(bs, 1, -1) + self.pos_start.expand(bs, 1, -1)

        with torch.amp.autocast('cuda', enabled=False):
            cond_BD_or_gss = self.shared_ada_lin(cond_BD.float()).float().contiguous()
        accu_BChw, cur_L, ret = None, 0, []  # current length, list of reconstructed images
        idx_Bl_list, idx_Bld_list = [], []

        if inference_mode:
            for b in self.unregistered_blocks: (b.sa if isinstance(b, CrossAttnBlock) else b.attn).kv_caching(True)
        else:
            assert self.num_block_chunks > 1
            for block_chunk_ in self.block_chunks:
                for module in block_chunk_.module.module:
                    (module.sa if isinstance(module, CrossAttnBlock) else module.attn).kv_caching(True)
            for block_chunk_ in self.car_block_chunks:
                for module in block_chunk_.module.module:
                    (module.sa if isinstance(module, CrossAttnBlock) else module.attn).kv_caching(True)
        
        abs_cfg_insertion_layers = []
        add_cfg_on_logits, add_cfg_on_probs = False, False
        leng = len(self.unregistered_blocks)
        for item in cfg_insertion_layer:
            if item == 0: # add cfg on logits
                add_cfg_on_logits = True
            elif item == 1: # add cfg on probs
                add_cfg_on_probs = True # todo in the future, we may want to add cfg on logits and probs
            elif item < 0: # determine to add cfg at item-th layer's output
                assert leng+item > 0, f'cfg_insertion_layer: {item} is not valid since len(unregistered_blocks)={self.num_block_chunks}'
                abs_cfg_insertion_layers.append(leng+item)
            else:
                raise ValueError(f'cfg_insertion_layer: {item} is not valid')


        ##############################################################################################



        h_div_w_template = h_div_w_templates[np.argmin(np.abs(1 - h_div_w_templates))]

        
        with open(img_path, 'rb') as f:
            print(img_path)
            img: PImage.Image = PImage.open(f)
            img = img.convert('RGB')

            #img = self.pad_image_to_256(img)
             
            tgt_h, tgt_w = dynamic_resolution_h_w[h_div_w_template]["1M"]['pixel']
            img_B3HW = self.transform(img, tgt_h, tgt_w).unsqueeze(0)

            print(img_B3HW.shape)

        
        img_B3HW=img_B3HW.to(last_stage.device, non_blocking=True)
        
        #img_B3HW_LQ = F.interpolate(img_B3HW, size=(256,256), mode='bicubic').unsqueeze(2)

        img_B3HW_LQ=img_B3HW.unsqueeze(2)
        #img_B3HW_HQB = F.interpolate(img_B3HW, size=(1024,1024), mode='bicubic').unsqueeze(2)

        start_time= time.time()
        raw_features_replace, _, _ = vae.encode_for_raw_features(img_B3HW_LQ, scale_schedule=scale_schedule)

        print("raw_features_replace")
        print(raw_features_replace.shape)
        
        start_m= time.time()
        pre_o_residual_codes = self.map_transformer(raw_features_replace.squeeze(2))
        end_m= time.time()
        
        print("map 时间")
        print(end_m-start_m)
 

        gt_ls_Bl = pre_o_residual_codes

        gt_leak = 7


        num_stages_minus_1 = len(scale_schedule)-1
        summed_codes = 0

        this_s=0
        this_e=1
        codes_list=[]
        print(scale_schedule)

        if which_cond == "LQ":
            hr_cond = F.interpolate(raw_features_replace.squeeze(-3), size=(128,128), mode='bicubic') 

        time_7_s=time.time()

        for si, pn in enumerate(scale_schedule):   # si: i-th segment
            if si == 7:
                time_7_e=time.time()
            if si<len(scale_schedule)-1:
                this_s=this_e
                this_e=this_s+scale_schedule[si+1][1]*scale_schedule[si+1][1]
            

            cfg = cfg_list[si]

            if si >= trunk_scale:
                break
            cur_L += np.array(pn).prod()

            need_to_pad = 0
            attn_fn = None
            if self.use_flex_attn:
                attn_fn = self.attn_fn_compile_dict.get(tuple(scale_schedule[:(si+1)]), None)

            # assert self.attn_bias_for_masking[:, :, last_L:cur_L, :cur_L].sum() == 0, f'AR with {(self.attn_bias_for_masking[:, :, last_L:cur_L, :cur_L] != 0).sum()} / {self.attn_bias_for_masking[:, :, last_L:cur_L, :cur_L].numel()} mask item'
            layer_idx = 0
            for block_idx, b in enumerate(self.block_chunks):
                # last_stage shape: [4, 1, 2048], cond_BD_or_gss.shape: [4, 1, 6, 2048], ca_kv[0].shape: [64, 2048], ca_kv[1].shape [5], ca_kv[2]: int
                if self.add_lvl_embeding_only_first_block and block_idx == 0:
                    last_stage = self.add_lvl_embeding(last_stage, si, scale_schedule, need_to_pad=need_to_pad)
                if not self.add_lvl_embeding_only_first_block: 
                    last_stage = self.add_lvl_embeding(last_stage, si, scale_schedule, need_to_pad=need_to_pad)
                
                for m in b.module:
                    last_stage = m(x=last_stage, cond_BD=cond_BD_or_gss, ca_kv=ca_kv, attn_bias_or_two_vector=None, attn_fn=attn_fn, scale_schedule=scale_schedule, rope2d_freqs_grid=self.rope2d_freqs_grid, scale_ind=si)
                    if (cfg != 1) and (layer_idx in abs_cfg_insertion_layers):
                        # print(f'add cfg={cfg} on {layer_idx}-th layer output')
                        last_stage = cfg * last_stage[:B] + (1-cfg) * last_stage[B:]
                        last_stage = torch.cat((last_stage, last_stage), 0)
                    layer_idx += 1
            
            if (cfg != 1) and add_cfg_on_logits:
                # print(f'add cfg on add_cfg_on_logits')
                logits_BlV = self.get_logits(last_stage, cond_BD).mul(1/tau_list[si])
                logits_BlV = cfg * logits_BlV[:B] + (1-cfg) * logits_BlV[B:]
            else:
                logits_BlV = self.get_logits(last_stage[:B], cond_BD[:B]).mul(1/tau_list[si])

            top_k = 2
            top_p = 0.97
            if self.use_bit_label:
                tmp_bs, tmp_seq_len = logits_BlV.shape[:2]
                logits_BlV = logits_BlV.reshape(tmp_bs, -1, 2)
                idx_Bld = sample_with_top_k_top_p_also_inplace_modifying_logits_(logits_BlV, rng=rng, top_k=top_k, top_p=top_p, num_samples=1)[:, :, 0] #hard
                #idx_Bld = self.sample_with_top_k_top_p_with_grad(logits_BlV,rng=rng, top_k=2,top_p=0.97,num_samples=1,temperature=0.1,hard=False ) #soft
                idx_Bld = idx_Bld.reshape(tmp_bs, tmp_seq_len, -1)
            else:
                idx_Bl = sample_with_top_k_top_p_also_inplace_modifying_logits_(logits_BlV, rng=rng, top_k=top_k, top_p=top_p, num_samples=1)[:, :, 0]
            if vae_type != 0:
                assert returns_vemb
                if si < gt_leak:
                    idx_Bld = gt_ls_Bl[si] 

                    if self.apply_spatial_patchify:
                        idx_Bld = idx_Bld.reshape(B,14,1,vae_scale_schedule[si][1],vae_scale_schedule[si][1])
                    else:
                        idx_Bld = idx_Bld.reshape(B,32,1,vae_scale_schedule[si][1],vae_scale_schedule[si][1])

                    idx_Bld, _, indx, loss = vae.quantizer.lfq(idx_Bld) #如果用o的话，需要变为量化再回来
                else:
                    assert pn[0] == 1
                    idx_Bld = idx_Bld.reshape(B, pn[1], pn[2], -1) # shape: [B, h, w, d] or [B, h, w, 4d]
                    if self.apply_spatial_patchify: # unpatchify operation
                        idx_Bld = idx_Bld.permute(0,3,1,2) # [B, 4d, h, w]
                        idx_Bld = torch.nn.functional.pixel_shuffle(idx_Bld, 2) # [B, d, 2h, 2w]
                        idx_Bld = idx_Bld.permute(0,2,3,1) # [B, 2h, 2w, d]
                    idx_Bld = idx_Bld.unsqueeze(1) # [B, 1, h, w, d] or [B, 1, 2h, 2w, d]


                if si < gt_leak:
                    codes = idx_Bld
                else:
                    codes = vae.quantizer.lfq.indices_to_codes(idx_Bld, label_type='bit_label') # [B, d, 1, h, w] or [B, d, 1, 2h, 2w]

                codes = F.interpolate(codes, size=vae_scale_schedule[-1], mode=vae.quantizer.z_interplote_up)
                codes_=codes
                codes_list.append(codes_)

                if si != num_stages_minus_1:


                    summed_codes += codes

                    if which_cond == "7sum" and si==6:
                        hr_cond = summed_codes.squeeze(-3)
                    # adjust
                    if adjust_type == 'adjust_last_6':
                        if si >= (gt_leak): # 7
                            summed_codes = self.adjust_network(summed_codes.squeeze(-3), hr_cond,(si-7)).unsqueeze(2)

                            #summed_codes_ = self.adjust_network(summed_codes.squeeze(-3), hr_cond,(si-7)).unsqueeze(2)
                            #summed_codes = summed_codes_ / 2 + summed_codes / 2

                    last_stage = F.interpolate(summed_codes, size=vae_scale_schedule[si+1], mode=vae.quantizer.z_interplote_down) # [B, d, 1, h, w] or [B, d, 1, 2h, 2w]
                    last_stage = last_stage.squeeze(-3) # [B, d, h, w] or [B, d, 2h, 2w]
                    # 这里就是输入了，而且是缩小过的，可以尝试在这里调节！   按理说，这里可以存图

                    this_input = self.sumcode_to_image(last_stage,vae)

                    # save_path="/home/notebook/data/group/kxt/Infinity_replace/result_image/ana_before_test_test_1/sumcode_pre_{}.png".format(si)
                    # os.makedirs('/home/notebook/data/group/kxt/Infinity_replace/result_image/ana_before_test_test_1/', exist_ok=True)
                    # cv2.imwrite(save_path, this_input.cpu().numpy()[0])   

                    if adjust_type == 'adjust_last_7_beforeinf' and si >= 6 : # 这里调节的是 7 8 9 10 11 12 的输入 对应 0 1 2 3 4 5 但调节的是下一个循环，所以从 6 开始， 实际现在的 si 是 6 7 8 9 10 11
                        print('last_stage')
                        last_stage = self.adjust_network(last_stage, hr_cond,(si-6))



                    if self.apply_spatial_patchify: # patchify operation
                        last_stage = torch.nn.functional.pixel_unshuffle(last_stage, 2) # [B, 4d, h, w]
                    last_stage = last_stage.reshape(*last_stage.shape[:2], -1) # [B, d, h*w] or [B, 4d, h*w]
                    last_stage = torch.permute(last_stage, [0,2,1]) # [B, h*w, d] or [B, h*w, 4d]
                else:
                    summed_codes += codes
                    # adjust
                    if adjust_type == 'adjust_last_sum':
                        summed_codes = self.adjust_network(summed_codes.squeeze(-3), hr_cond, 0).unsqueeze(2)
                        pass
                        
                    if adjust_type == 'adjust_last_sum_small':
                        summed_codes = self.adjust_network(summed_codes.squeeze(-3), hr_cond).unsqueeze(2)
                        
                    if  adjust_type == 'adjust_last_6':
                        summed_codes = self.adjust_network(summed_codes.squeeze(-3), hr_cond,(si-7) ).unsqueeze(2)

                        #summed_codes_ = self.adjust_network(summed_codes.squeeze(-3), hr_cond,(si-7) ).unsqueeze(2)
                        #summed_codes = summed_codes_ / 2 + summed_codes / 2
                        pass
                    
                    if adjust_type == 'adjust_last_7_beforeinf': # 这里调节最后一个 si-6 = 12 -6 = 5
                        summed_codes = self.adjust_network(summed_codes.squeeze(-3), hr_cond, 6 ).unsqueeze(2) #训练时忘记用了
                        #pass
            else:
                if si < gt_leak:
                    idx_Bld = gt_ls_Bl[si]
                h_BChw = self.quant_only_used_in_inference[0].embedding(idx_Bl).float()   # BlC

                # h_BChw = h_BChw.float().transpose_(1, 2).reshape(B, self.d_vae, scale_schedule[si][0], scale_schedule[si][1])
                h_BChw = h_BChw.transpose_(1, 2).reshape(B, self.d_vae, scale_schedule[si][0], scale_schedule[si][1], scale_schedule[si][2])
                ret.append(h_BChw if returns_vemb != 0 else idx_Bl)
                idx_Bl_list.append(idx_Bl)
                if si != num_stages_minus_1:
                    accu_BChw, last_stage = self.quant_only_used_in_inference[0].one_step_fuse(si, num_stages_minus_1+1, accu_BChw, h_BChw, scale_schedule)
            
            if si != num_stages_minus_1:
                # 为下一个scale做
                last_stage = self.word_embed(self.norm0_ve(last_stage))
                last_stage = last_stage.repeat(bs//B, 1, 1)


        if inference_mode:
            for b in self.unregistered_blocks: (b.sa if isinstance(b, CrossAttnBlock) else b.attn).kv_caching(False)
        else:
            assert self.num_block_chunks > 1
            for block_chunk_ in self.block_chunks:
                for module in block_chunk_.module.module:
                    (module.sa if isinstance(module, CrossAttnBlock) else module.attn).kv_caching(False)

        if not ret_img:
            return ret, idx_Bl_list, []


        if vae_type != 0:
            #img = vae.decode(summed_codes)
            img = vae.decode(summed_codes.squeeze(-3))
        else:
            img = vae.viz_from_ms_h_BChw(ret, scale_schedule=scale_schedule, same_shape=True, last_one=True)


        end_time=time.time()
        print("时间")
        print(end_time-start_time)

        print("前7时间")
        print(time_7_e-time_7_s)

        img = (img + 1) / 2
        img = img.permute(0, 2, 3, 1).mul_(255).to(torch.uint8).flip(dims=(3,))

        return ret, idx_Bl_list, img
    
    @torch.no_grad()
    def sumcode_to_image(self,sum_code, vae):
        if sum_code.dim() == 5:
            sum_code = sum_code.squeeze(-3)
        img = vae.decode(sum_code)
        #codes变回image

        img = (img + 1) / 2
        img = img.permute(0, 2, 3, 1).mul_(255).to(torch.uint8).flip(dims=(3,))

        return img

    @torch.no_grad()
    def autoregressive_infer_cfg_demo(
        self,
        vae=None,
        scale_schedule=None,
        label_B_or_BLT=None,
        B=1, negative_label_B_or_BLT=None, force_gt_Bhw=None,
        g_seed=None, cfg_list=[], tau_list=[], cfg_sc=3, top_k=0, top_p=0.0,
        returns_vemb=0, ratio_Bl1=None, gumbel=0, norm_cfg=False,
        cfg_exp_k: float=0.0, cfg_insertion_layer=[-5],
        vae_type=0, softmax_merge_topk=-1, ret_img=False,
        trunk_scale=0,
        gt_leak=0, gt_ls_Bl=None,
        inference_mode=False,
        save_img_path=None,
        sampling_per_bits=1,
        img_path=1,
    ):   # returns List[idx_Bl]
        if g_seed is None: rng = None
        else: self.rng.manual_seed(g_seed); rng = self.rng
        assert len(cfg_list) >= len(scale_schedule)
        assert len(tau_list) >= len(scale_schedule)

        # scale_schedule is used by infinity, vae_scale_schedule is used by vae if there exists a spatial patchify, 
        # we need to convert scale_schedule to vae_scale_schedule by multiply 2 to h and w
        if self.apply_spatial_patchify:
            vae_scale_schedule = [(pt, 2*ph, 2*pw) for pt, ph, pw in scale_schedule]
        else:
            vae_scale_schedule = scale_schedule
        
        kv_compact, lens, cu_seqlens_k, max_seqlen_k = label_B_or_BLT
        if any(np.array(cfg_list) != 1):
            bs = 2*B
            if not negative_label_B_or_BLT:
                kv_compact_un = kv_compact.clone()
                total = 0
                for le in lens:
                    kv_compact_un[total:total+le] = (self.cfg_uncond)[:le]
                    total += le
                kv_compact = torch.cat((kv_compact, kv_compact_un), dim=0)
                cu_seqlens_k = torch.cat((cu_seqlens_k, cu_seqlens_k[1:]+cu_seqlens_k[-1]), dim=0)
            else:
                kv_compact_un, lens_un, cu_seqlens_k_un, max_seqlen_k_un = negative_label_B_or_BLT
                kv_compact = torch.cat((kv_compact, kv_compact_un), dim=0)
                cu_seqlens_k = torch.cat((cu_seqlens_k, cu_seqlens_k_un[1:]+cu_seqlens_k[-1]), dim=0)
                max_seqlen_k = max(max_seqlen_k, max_seqlen_k_un)
        else:
            bs = B

        kv_compact = self.text_norm(kv_compact)
        sos = cond_BD = self.text_proj_for_sos((kv_compact, cu_seqlens_k, max_seqlen_k)) # sos shape: [2, 4096]
        kv_compact = self.text_proj_for_ca(kv_compact) # kv_compact shape: [304, 4096]
        ca_kv = kv_compact, cu_seqlens_k, max_seqlen_k
        last_stage = sos.unsqueeze(1).expand(bs, 1, -1) + self.pos_start.expand(bs, 1, -1)

        with torch.amp.autocast('cuda', enabled=False):
            cond_BD_or_gss = self.shared_ada_lin(cond_BD.float()).float().contiguous()
        accu_BChw, cur_L, ret = None, 0, []  # current length, list of reconstructed images
        idx_Bl_list, idx_Bld_list = [], []

        if inference_mode:
            for b in self.unregistered_blocks: (b.sa if isinstance(b, CrossAttnBlock) else b.attn).kv_caching(True)
        else:
            assert self.num_block_chunks > 1
            for block_chunk_ in self.block_chunks:
                for module in block_chunk_.module.module:
                    (module.sa if isinstance(module, CrossAttnBlock) else module.attn).kv_caching(True)
        
        abs_cfg_insertion_layers = []
        add_cfg_on_logits, add_cfg_on_probs = False, False
        leng = len(self.unregistered_blocks)
        for item in cfg_insertion_layer:
            if item == 0: # add cfg on logits
                add_cfg_on_logits = True
            elif item == 1: # add cfg on probs
                add_cfg_on_probs = True # todo in the future, we may want to add cfg on logits and probs
            elif item < 0: # determine to add cfg at item-th layer's output
                assert leng+item > 0, f'cfg_insertion_layer: {item} is not valid since len(unregistered_blocks)={self.num_block_chunks}'
                abs_cfg_insertion_layers.append(leng+item)
            else:
                raise ValueError(f'cfg_insertion_layer: {item} is not valid')


        ##############################################################################################


        def transform(pil_img, tgt_h, tgt_w):
            width, height = pil_img.size
            if width / height <= tgt_w / tgt_h:
                resized_width = tgt_w
                resized_height = int(tgt_w / (width / height))
            else:
                resized_height = tgt_h
                resized_width = int((width / height) * tgt_h)
            #pil_img = pil_img.resize((resized_width, resized_height), resample=PImage.LANCZOS)
            # crop the center out
            arr = np.array(pil_img)
            crop_y = (arr.shape[0] - tgt_h) // 2
            crop_x = (arr.shape[1] - tgt_w) // 2
            im = to_tensor(arr[crop_y: crop_y + tgt_h, crop_x: crop_x + tgt_w])
            # print(f'im size {im.shape}')
            return im.add(im).add_(-1)
        


        h_div_w_template = h_div_w_templates[np.argmin(np.abs(1 - h_div_w_templates))]


        with open("/home/notebook/data/group/kxt/Infinity_replace/result_image/INFSR_demo/001.png", 'rb') as f:
        
            img: PImage.Image = PImage.open(f)
            img = img.convert('RGB')
            img = img.crop((172,0, 852, 680))
            # image[:,172:852,:]
            img = img.resize((1024, 1024), Image.BICUBIC)

            img = img.resize((32, 32), Image.BICUBIC)
            img = img.resize((1024, 1024), Image.BICUBIC)
             

            tgt_h, tgt_w = dynamic_resolution_h_w[h_div_w_template]["1M"]['pixel']
            img_B3HW = transform(img, tgt_h, tgt_w).unsqueeze(0)
            
            print("img_B3HW")
            print(img_B3HW.shape)

        
        img_B3HW=img_B3HW.to(last_stage.device, non_blocking=True)
        
        img_B3HW = F.interpolate(img_B3HW, size=(1024,1024), mode='bicubic').unsqueeze(2)


        start_time= time.time()
        raw_features_replace, _, _ = vae.encode_for_raw_features(img_B3HW, scale_schedule=scale_schedule)

        print("raw_features_replace")
        print(raw_features_replace.shape)

        
        self.bitwise_self_correction=BitwiseSelfCorrection_forcon(vae,None)
        #self.bitwise_self_correction_forreplace = BitwiseSelfCorrection_forreplace(vae, None)

        x_BLC_wo_prefix, gt_ms_idx_Bl,_ = self.bitwise_self_correction.flip_requant(vae_scale_schedule, img_B3HW, raw_features_replace, last_stage.device)

        gt_ls_Bl = gt_ms_idx_Bl

        
        num_stages_minus_1 = len(scale_schedule)-1
        summed_codes = 0
        for si, pn in enumerate(scale_schedule):   # si: i-th segment
            cfg = cfg_list[si]
            if si >= trunk_scale:
                break
            cur_L += np.array(pn).prod()

            need_to_pad = 0
            attn_fn = None
            if self.use_flex_attn:
                # need_to_pad = (self.pad_to_multiplier - cur_L % self.pad_to_multiplier) % self.pad_to_multiplier
                # if need_to_pad:
                #     last_stage = F.pad(last_stage, (0, 0, 0, need_to_pad))
                attn_fn = self.attn_fn_compile_dict.get(tuple(scale_schedule[:(si+1)]), None)

            # assert self.attn_bias_for_masking[:, :, last_L:cur_L, :cur_L].sum() == 0, f'AR with {(self.attn_bias_for_masking[:, :, last_L:cur_L, :cur_L] != 0).sum()} / {self.attn_bias_for_masking[:, :, last_L:cur_L, :cur_L].numel()} mask item'
            layer_idx = 0
            for block_idx, b in enumerate(self.block_chunks):
                # last_stage shape: [4, 1, 2048], cond_BD_or_gss.shape: [4, 1, 6, 2048], ca_kv[0].shape: [64, 2048], ca_kv[1].shape [5], ca_kv[2]: int
                if self.add_lvl_embeding_only_first_block and block_idx == 0:
                    last_stage = self.add_lvl_embeding(last_stage, si, scale_schedule, need_to_pad=need_to_pad)
                if not self.add_lvl_embeding_only_first_block: 
                    last_stage = self.add_lvl_embeding(last_stage, si, scale_schedule, need_to_pad=need_to_pad)
                
                for m in b.module:
                    last_stage = m(x=last_stage, cond_BD=cond_BD_or_gss, ca_kv=ca_kv, attn_bias_or_two_vector=None, attn_fn=attn_fn, scale_schedule=scale_schedule, rope2d_freqs_grid=self.rope2d_freqs_grid, scale_ind=si)
                    if (cfg != 1) and (layer_idx in abs_cfg_insertion_layers):
                        # print(f'add cfg={cfg} on {layer_idx}-th layer output')
                        last_stage = cfg * last_stage[:B] + (1-cfg) * last_stage[B:]
                        last_stage = torch.cat((last_stage, last_stage), 0)
                    layer_idx += 1
            
            if (cfg != 1) and add_cfg_on_logits:
                # print(f'add cfg on add_cfg_on_logits')
                logits_BlV = self.get_logits(last_stage, cond_BD).mul(1/tau_list[si])
                logits_BlV = cfg * logits_BlV[:B] + (1-cfg) * logits_BlV[B:]
            else:
                logits_BlV = self.get_logits(last_stage[:B], cond_BD[:B]).mul(1/tau_list[si])
            
            if self.use_bit_label:
                tmp_bs, tmp_seq_len = logits_BlV.shape[:2]
                logits_BlV = logits_BlV.reshape(tmp_bs, -1, 2)
                idx_Bld = sample_with_top_k_top_p_also_inplace_modifying_logits_(logits_BlV, rng=rng, top_k=top_k or self.top_k, top_p=top_p or self.top_p, num_samples=1)[:, :, 0]
                idx_Bld = idx_Bld.reshape(tmp_bs, tmp_seq_len, -1)
            else:
                idx_Bl = sample_with_top_k_top_p_also_inplace_modifying_logits_(logits_BlV, rng=rng, top_k=top_k or self.top_k, top_p=top_p or self.top_p, num_samples=1)[:, :, 0]
            if vae_type != 0:
                assert returns_vemb
                if si < gt_leak:
                    idx_Bld = gt_ls_Bl[si]

                    print(idx_Bld.shape)

                    # idx_Bld = idx_Bld.reshape(B, pn[1], pn[2], -1) # shape: [B, h, w, d] or [B, h, w, 4d]
                    # if self.apply_spatial_patchify: # unpatchify operation
                    #     idx_Bld = idx_Bld.permute(0,3,1,2) # [B, 4d, h, w]
                    #     idx_Bld = torch.nn.functional.pixel_shuffle(idx_Bld, 2) # [B, d, 2h, 2w]
                    #     idx_Bld = idx_Bld.permute(0,2,3,1) # [B, 2h, 2w, d]
                    # idx_Bld = idx_Bld.unsqueeze(1) # [B, 1, h, w, d] or [B, 1, 2h, 2w, d]

                else:
                    assert pn[0] == 1
                    idx_Bld = idx_Bld.reshape(B, pn[1], pn[2], -1) # shape: [B, h, w, d] or [B, h, w, 4d]
                    if self.apply_spatial_patchify: # unpatchify operation
                        idx_Bld = idx_Bld.permute(0,3,1,2) # [B, 4d, h, w]
                        idx_Bld = torch.nn.functional.pixel_shuffle(idx_Bld, 2) # [B, d, 2h, 2w]
                        idx_Bld = idx_Bld.permute(0,2,3,1) # [B, 2h, 2w, d]
                    idx_Bld = idx_Bld.unsqueeze(1) # [B, 1, h, w, d] or [B, 1, 2h, 2w, d]

                idx_Bld_list.append(idx_Bld)
                codes = vae.quantizer.lfq.indices_to_codes(idx_Bld, label_type='bit_label') # [B, d, 1, h, w] or [B, d, 1, 2h, 2w]
                print('codes')
                print(codes.shape)

                if si != num_stages_minus_1:
                    summed_codes += F.interpolate(codes, size=vae_scale_schedule[-1], mode=vae.quantizer.z_interplote_up)
                    last_stage = F.interpolate(summed_codes, size=vae_scale_schedule[si+1], mode=vae.quantizer.z_interplote_down) # [B, d, 1, h, w] or [B, d, 1, 2h, 2w]
                    last_stage = last_stage.squeeze(-3) # [B, d, h, w] or [B, d, 2h, 2w]
                    if self.apply_spatial_patchify: # patchify operation
                        last_stage = torch.nn.functional.pixel_unshuffle(last_stage, 2) # [B, 4d, h, w]
                    last_stage = last_stage.reshape(*last_stage.shape[:2], -1) # [B, d, h*w] or [B, 4d, h*w]
                    last_stage = torch.permute(last_stage, [0,2,1]) # [B, h*w, d] or [B, h*w, 4d]
                else:
                    summed_codes += codes
            else:
                if si < gt_leak:
                    idx_Bl = gt_ls_Bl[si]
                h_BChw = self.quant_only_used_in_inference[0].embedding(idx_Bl).float()   # BlC

                # h_BChw = h_BChw.float().transpose_(1, 2).reshape(B, self.d_vae, scale_schedule[si][0], scale_schedule[si][1])
                h_BChw = h_BChw.transpose_(1, 2).reshape(B, self.d_vae, scale_schedule[si][0], scale_schedule[si][1], scale_schedule[si][2])
                ret.append(h_BChw if returns_vemb != 0 else idx_Bl)
                idx_Bl_list.append(idx_Bl)
                if si != num_stages_minus_1:
                    accu_BChw, last_stage = self.quant_only_used_in_inference[0].one_step_fuse(si, num_stages_minus_1+1, accu_BChw, h_BChw, scale_schedule)
            
            if si != num_stages_minus_1:
                last_stage = self.word_embed(self.norm0_ve(last_stage))
                last_stage = last_stage.repeat(bs//B, 1, 1)

        if inference_mode:
            for b in self.unregistered_blocks: (b.sa if isinstance(b, CrossAttnBlock) else b.attn).kv_caching(False)
        else:
            assert self.num_block_chunks > 1
            for block_chunk_ in self.block_chunks:
                for module in block_chunk_.module.module:
                    (module.sa if isinstance(module, CrossAttnBlock) else module.attn).kv_caching(False)

        if not ret_img:
            return ret, idx_Bl_list, []
        
        if vae_type != 0:
            img = vae.decode(summed_codes.squeeze(-3))
        else:
            img = vae.viz_from_ms_h_BChw(ret, scale_schedule=scale_schedule, same_shape=True, last_one=True)

        img = (img + 1) / 2
        img = img.permute(0, 2, 3, 1).mul_(255).to(torch.uint8).flip(dims=(3,))
        return ret, idx_Bl_list, img

    @for_visualize
    def vis_key_params(self, ep):
        return
    
    def load_state_dict(self, state_dict: Dict[str, Any], strict=False, assign=False):
        for k in state_dict:
            if 'cfg_uncond' in k:
                old, new = state_dict[k], self.cfg_uncond.data
                min_tlen = min(old.shape[0], new.shape[0])
                if min_tlen == old.shape[0]:
                    state_dict[k] = torch.cat((old.to(device=new.device, dtype=new.dtype), new[min_tlen:]))
                else:
                    state_dict[k] = old[:min_tlen]
        
        for buf_name in ('lvl_1L', 'attn_bias_for_masking', 'Infinity_visible_kvlen', 'Infinity_invisible_qlen'):
            state_dict.pop(buf_name, None)
            if hasattr(self, buf_name):
                state_dict[buf_name] = getattr(self, buf_name)
        
        return super().load_state_dict(state_dict=state_dict, strict=strict, assign=assign)
    
    def special_init(
        self,
        aln_init: float,
        aln_gamma_init: float,
        scale_head: float,
        scale_proj: int,
    ):
        # init head's norm
        if isinstance(self.head_nm, AdaLNBeforeHead):
            self.head_nm.ada_lin[-1].weight.data.mul_(aln_init)    # there's no gamma for head
            if hasattr(self.head_nm.ada_lin[-1], 'bias') and self.head_nm.ada_lin[-1].bias is not None:
                self.head_nm.ada_lin[-1].bias.data.zero_()
        
        # init head's proj
        if scale_head >= 0:
            if isinstance(self.head, nn.Linear):
                self.head.weight.data.mul_(scale_head)
                self.head.bias.data.zero_()
            elif isinstance(self.head, nn.Sequential):
                self.head[-1].weight.data.mul_(scale_head)
                self.head[-1].bias.data.zero_()
        
        depth = len(self.unregistered_blocks)
        for block_idx, sab in enumerate(self.unregistered_blocks):
            sab: Union[SelfAttnBlock, CrossAttnBlock]
            # init proj
            scale = 1 / math.sqrt(2*depth if scale_proj == 1 else 2*(1 + block_idx))
            if scale_proj == 1:
                if self.t2i:
                    sab.sa.proj.weight.data.mul_(scale)
                    sab.ca.proj.weight.data.mul_(scale)
                else:
                    sab.attn.proj.weight.data.mul_(scale)
                sab.ffn.fc2.weight.data.mul_(scale)
            # if sab.using_swiglu:
            #     nn.init.ones_(sab.ffn.fcg.bias)
            #     nn.init.trunc_normal_(sab.ffn.fcg.weight, std=1e-5)
            
            # init ada_lin
            if hasattr(sab, 'ada_lin'):
                lin = sab.ada_lin[-1]
                lin.weight.data[:2*self.C].mul_(aln_gamma_init)     # init gamma
                lin.weight.data[2*self.C:].mul_(aln_init)           # init scale and shift
                if hasattr(lin, 'bias') and lin.bias is not None:
                    lin.bias.data.zero_()
            elif hasattr(sab, 'ada_gss'):
                sab.ada_gss.data[:, :, :2, :].mul_(aln_gamma_init)  # init gamma
                sab.ada_gss.data[:, :, 2:, :].mul_(aln_init)        # init scale and shift
    
    def extra_repr(self):
        return f'drop_path_rate={self.drop_path_rate}'
    
    def get_layer_id_and_scale_exp(self, para_name: str):
        raise NotImplementedError

def sample_with_top_k_top_p_also_inplace_modifying_logits_(logits_BlV: torch.Tensor, top_k: int = 0, top_p: float = 0.0, rng=None, num_samples=1) -> torch.Tensor:  # return idx, shaped (B, l)
    B, l, V = logits_BlV.shape
    if top_k > 0:
        top_k = min(top_k, V)

        idx_to_remove = logits_BlV < logits_BlV.topk(top_k, largest=True, sorted=False, dim=-1)[0].amin(dim=-1, keepdim=True)
        logits_BlV.masked_fill_(idx_to_remove, -torch.inf)
    if top_p > 0:
        sorted_logits, sorted_idx = logits_BlV.sort(dim=-1, descending=False)
        sorted_idx_to_remove = sorted_logits.softmax(dim=-1).cumsum_(dim=-1) <= (1 - top_p)
        sorted_idx_to_remove[..., -1:] = False
        logits_BlV.masked_fill_(sorted_idx_to_remove.scatter(sorted_idx.ndim - 1, sorted_idx, sorted_idx_to_remove), -torch.inf)
    # sample (have to squeeze cuz multinomial can only be used on 2D tensor)
    replacement = num_samples >= 0
    num_samples = abs(num_samples)
    return torch.multinomial(logits_BlV.softmax(dim=-1).view(-1, V), num_samples=num_samples, replacement=replacement, generator=rng).view(B, l, num_samples)

def sampling_with_top_k_top_p_also_inplace_modifying_probs_(probs_BlV: torch.Tensor, top_k: int = 0, top_p: float = 0.0, rng=None, num_samples=1) -> torch.Tensor:  # return idx, shaped (B, l)
    B, l, V = probs_BlV.shape
    if top_k > 0:
        top_k = min(top_k, V)
        idx_to_remove = probs_BlV < probs_BlV.topk(top_k, largest=True, sorted=False, dim=-1)[0].amin(dim=-1, keepdim=True)
        probs_BlV.masked_fill_(idx_to_remove, 0)
    if top_p > 0:
        sorted_probs, sorted_idx = probs_BlV.sort(dim=-1, descending=False)
        sorted_idx_to_remove = sorted_probs.softmax(dim=-1).cumsum_(dim=-1) <= (1 - top_p)
        sorted_idx_to_remove[..., -1:] = False
        probs_BlV.masked_fill_(sorted_idx_to_remove.scatter(sorted_idx.ndim - 1, sorted_idx, sorted_idx_to_remove), 0)
    # sample (have to squeeze cuz multinomial can only be used on 2D tensor)
    probs_BlV = probs_BlV / probs_BlV.sum(-1, keepdims=True)
    replacement = num_samples >= 0
    num_samples = abs(num_samples)
    return torch.multinomial(probs_BlV.view(-1, V), num_samples=num_samples, replacement=replacement, generator=rng).view(B, l, num_samples)


def get_params_num(d, w, mlp):
    m = round(mlp * w / 256) * 256
    s = d * (w**2 * 8 + w*m * 2)    # sa+ca, mlp
    s += w**2 * 6       # saln
    s += 4096 * w       # pred
    s += 32 * w         # we
    
    Ct5 = 4096
    s += Ct5*w * 4      # T5 attn pool
    s += Ct5*w + w*w    # T5 mlp
    return f'{s/1e9:.2f}B'


TIMM_KEYS = {'img_size', 'pretrained', 'pretrained_cfg', 'pretrained_cfg_overlay', 'global_pool'}

@register_model
def infinity_2b(depth=32, embed_dim=2048, num_heads=2048//128, drop_path_rate=0.1, **kwargs): return Infinity(depth=depth, embed_dim=embed_dim, num_heads=num_heads, mlp_ratio=4, drop_path_rate=drop_path_rate, **{k: v for k, v in kwargs.items() if k not in TIMM_KEYS})

@register_model
def infinity_8b(depth=40, embed_dim=3584, num_heads=28, drop_path_rate=0.1, **kwargs): return Infinity(depth=depth, embed_dim=embed_dim, num_heads=num_heads, mlp_ratio=4, drop_path_rate=drop_path_rate, **{k: v for k, v in kwargs.items() if k not in TIMM_KEYS})

@register_model
def infinity_20b(depth=58, embed_dim=4608, num_heads=4608//128, drop_path_rate=0.25, **kwargs): return Infinity(depth=depth, embed_dim=embed_dim, num_heads=num_heads, mlp_ratio=4, drop_path_rate=drop_path_rate, **{k: v for k, v in kwargs.items() if k not in TIMM_KEYS})

# model configuration for scaling Infinity transformer
@register_model
def infinity_layer12(depth=12, embed_dim=768, num_heads=8, drop_path_rate=0.1, **kwargs): 
    return Infinity(depth=depth, embed_dim=embed_dim, num_heads=num_heads, mlp_ratio=4, drop_path_rate=drop_path_rate, **{k: v for k, v in kwargs.items() if k not in TIMM_KEYS})
@register_model
def infinity_layer16(depth=16, embed_dim=1152, num_heads=12, drop_path_rate=0.1, **kwargs): 
    return Infinity(depth=depth, embed_dim=embed_dim, num_heads=num_heads, mlp_ratio=4, drop_path_rate=drop_path_rate, **{k: v for k, v in kwargs.items() if k not in TIMM_KEYS})
@register_model
def infinity_layer24(depth=24, embed_dim=1536, num_heads=16, drop_path_rate=0.1, **kwargs): 
    return Infinity(depth=depth, embed_dim=embed_dim, num_heads=num_heads, mlp_ratio=4, drop_path_rate=drop_path_rate, **{k: v for k, v in kwargs.items() if k not in TIMM_KEYS})
@register_model
def infinity_layer32(depth=32, embed_dim=2080, num_heads=20, drop_path_rate=0.1, **kwargs): 
    return Infinity(depth=depth, embed_dim=embed_dim, num_heads=num_heads, mlp_ratio=4, drop_path_rate=drop_path_rate, **{k: v for k, v in kwargs.items() if k not in TIMM_KEYS})
@register_model
def infinity_layer40(depth=40, embed_dim=2688, num_heads=24, drop_path_rate=0.1, **kwargs): 
    return Infinity(depth=depth, embed_dim=embed_dim, num_heads=num_heads, mlp_ratio=4, drop_path_rate=drop_path_rate, **{k: v for k, v in kwargs.items() if k not in TIMM_KEYS})
@register_model
def infinity_layer48(depth=48, embed_dim=3360, num_heads=28, drop_path_rate=0.1, **kwargs): 
    return Infinity(depth=depth, embed_dim=embed_dim, num_heads=num_heads, mlp_ratio=4, drop_path_rate=drop_path_rate, **{k: v for k, v in kwargs.items() if k not in TIMM_KEYS})
