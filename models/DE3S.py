import torch
import math
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import trunc_normal_
import random


class SameConv1d(nn.Module):
    def __init__(self, ni, nf, kernel_size, stride=1, dilation=1, **kwargs):
        super().__init__()
        self.conv = nn.Conv1d(ni, nf, kernel_size, stride=stride,
                              padding=(kernel_size - 1) // 2 * dilation,
                              dilation=dilation, **kwargs)

    def forward(self, x):
        return self.conv(x)


class CausalConv1d(nn.Module):
    def __init__(self, ni, nf, kernel_size, stride=1, dilation=1, **kwargs):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(ni, nf, kernel_size, stride=stride,
                              padding=padding, dilation=dilation, **kwargs)

    def forward(self, x):
        x = self.conv(x)
        return x[:, :, :-self.conv.padding[0]] if self.conv.padding[0] > 0 else x


def init_linear(module, init='auto', bias_std=0.01):
    if init == 'auto':
        if hasattr(module, 'weight') and module.weight is not None:
            nn.init.kaiming_uniform_(module.weight)
        if hasattr(module, 'bias') and module.bias is not None:
            nn.init.constant_(module.bias, 0)
    else:
        if hasattr(module, 'weight') and module.weight is not None:
            if init == 'xavier':
                nn.init.xavier_uniform_(module.weight)
            elif init == 'zeros':
                nn.init.zeros_(module.weight)
        if hasattr(module, 'bias') and module.bias is not None:
            nn.init.constant_(module.bias, 0)


class AdaptiveNorm1d(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        if x.size(0) > 1:
            mean = x.mean(dim=[0, 2], keepdim=True)
            var = x.var(dim=[0, 2], keepdim=True, unbiased=False)
        else:
            mean = x.mean(dim=[1, 2], keepdim=True)
            var = x.var(dim=[1, 2], keepdim=True, unbiased=False)

        x = (x - mean) / torch.sqrt(var + 1e-5)
        x = x * self.weight.view(1, -1, 1) + self.bias.view(1, -1, 1)
        return x


class Concat(nn.Module):
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim

    def forward(self, *x):
        return torch.cat(*x, dim=self.dim)

    def __repr__(self):
        return f'{self.__class__.__name__}(dim={self.dim})'


def Conv1d(ni, nf, kernel_size=None, ks=None, stride=1, padding='same', dilation=1, init='auto', bias_std=0.01, **kwargs):
    assert not (
        kernel_size and ks), 'use kernel_size or ks but not both simultaneously'
    assert kernel_size is not None or ks is not None, 'you need to pass a ks'
    kernel_size = kernel_size or ks

    # 处理偶核的特殊情况
    if kernel_size % 2 == 0 and padding == 'same':
        padding_val = kernel_size // 2
    else:
        padding_val = (kernel_size - 1) // 2

    if padding == 'same':
        if kernel_size % 2 == 1:
            conv = nn.Conv1d(ni, nf, kernel_size, stride=stride,
                             padding=padding_val * dilation, dilation=dilation, **kwargs)
        else:
            conv = SameConv1d(ni, nf, kernel_size,
                              stride=stride, dilation=dilation, **kwargs)
    elif padding == 'causal':
        conv = CausalConv1d(ni, nf, kernel_size,
                            stride=stride, dilation=dilation, **kwargs)
    elif padding == 'valid':
        conv = nn.Conv1d(ni, nf, kernel_size, stride=stride,
                         padding=0, dilation=dilation, **kwargs)
    else:
        conv = nn.Conv1d(ni, nf, kernel_size, stride=stride,
                         padding=padding, dilation=dilation, **kwargs)

    init_linear(conv, init=init, bias_std=bias_std)
    return conv


class InceptionModule(nn.Module):
    def __init__(self, ni, nf, ks=40, bottleneck=True):
        super().__init__()
        ks = [ks // (2**i) for i in range(3)]
        ks = [k if k % 2 != 0 else k - 1 for k in ks]  # 确保核大小为奇数
        self.bottleneck = Conv1d(
            ni, nf, 1, bias=False) if bottleneck else nn.Identity()
        self.convs = nn.ModuleList(
            [Conv1d(nf if bottleneck else ni, nf, k, bias=False) for k in ks])
        self.maxconvpool = nn.Sequential(
            *[nn.MaxPool1d(3, stride=1, padding=1), Conv1d(ni, nf, 1, bias=False)])
        self.concat = Concat()
        self.bn = AdaptiveNorm1d(nf * 4)
        self.act = nn.GELU()

    def forward(self, x):
        input_tensor = x
        x = self.bottleneck(input_tensor)
        conv_outputs = [conv(x) for conv in self.convs]
        maxpool_output = self.maxconvpool(input_tensor)
        all_outputs = conv_outputs + [maxpool_output]
        x = self.concat(all_outputs)
        return self.act(self.bn(x))


class SparseDispatcher(object):
    def __init__(self, num_experts, gates):
        self._gates = gates
        self._num_experts = num_experts
        sorted_experts, index_sorted_experts = torch.nonzero(gates).sort(0)
        _, self._expert_index = sorted_experts.split(1, dim=1)
        self._batch_index = torch.nonzero(gates)[index_sorted_experts[:, 1], 0]
        self._part_sizes = (gates > 0).sum(0).tolist()
        gates_exp = gates[self._batch_index.flatten()]
        self._nonzero_gates = torch.gather(gates_exp, 1, self._expert_index)

    def dispatch(self, inp):
        inp_exp = inp[self._batch_index].squeeze(1)
        return torch.split(inp_exp, self._part_sizes, dim=0)

    def combine(self, expert_out, multiply_by_gates=True):
        stitched = torch.cat(expert_out, 0)
        if multiply_by_gates:
            stitched = stitched.mul(self._nonzero_gates)
        zeros = torch.zeros(self._gates.size(0), expert_out[-1].size(1),
                            requires_grad=True, device=stitched.device)
        combined = zeros.index_add(0, self._batch_index, stitched.float())
        return combined

    def expert_to_gates(self):
        return torch.split(self._nonzero_gates, self._part_sizes, dim=0)


class MLP(nn.Module):
    def __init__(self, input_size, output_size, hidden_size, dropout=0.15):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.gelu = nn.GELU()
        self.dropout = nn.Dropout(p=dropout)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        out = self.fc1(x)
        out = self.gelu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        return out


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.normalize(x, dim=-1) * self.gamma * self.scale


class MultiHeadAttention(nn.Module):
    def __init__(self, emb_dim, num_heads, dropout=0.15):
        super().__init__()
        self.emb_dim = emb_dim
        self.num_heads = num_heads
        self.head_dim = emb_dim // num_heads

        assert self.head_dim * num_heads == emb_dim, "emb_dim must be divisible by num_heads"

        self.q_proj = nn.Linear(emb_dim, emb_dim)
        self.k_proj = nn.Linear(emb_dim, emb_dim)
        self.v_proj = nn.Linear(emb_dim, emb_dim)
        self.out_proj = nn.Linear(emb_dim, emb_dim)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        batch_size, seq_len, _ = x.shape

        # 投影到Q, K, V
        q = self.q_proj(x).view(batch_size, seq_len,
                                self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len,
                                self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len,
                                self.num_heads, self.head_dim).transpose(1, 2)

        attn_scores = torch.matmul(
            q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.attn_dropout(attn_probs)

        attn_output = torch.matmul(attn_probs, v)
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.emb_dim)

        attn_output = self.out_proj(attn_output)
        attn_output = self.resid_dropout(attn_output)

        return attn_output


class MoE_Block(nn.Module):
    def __init__(self, input_size, output_size, num_experts, hidden_size, k=1, dropout=0.15):
        super(MoE_Block, self).__init__()
        self.num_experts = num_experts
        self.output_size = output_size
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.k = k

        self.experts = nn.ModuleList(
            [MLP(self.input_size, self.output_size, self.hidden_size, dropout) for i in range(self.num_experts)])

        self.w_gate = nn.Parameter(torch.zeros(
            input_size, num_experts), requires_grad=True)
        self.rmsnorm = RMSNorm(dim=self.output_size)
        self.act = nn.GELU()
        self.apply(self._init_weights)

        self.softplus = nn.Softplus()
        self.softmax = nn.Softmax(1)
        self.register_buffer("mean", torch.tensor([0.0]))
        self.register_buffer("std", torch.tensor([1.0]))
        assert (self.k <= self.num_experts)

        self.register_buffer('expert_activation_sum',
                             torch.zeros(num_experts))
        self.register_buffer('active_expert_mask', torch.ones(
            num_experts, dtype=torch.bool))

    def _init_weights(self, m):
        if isinstance(m, nn.Parameter):
            if m.data.dim() > 1:
                trunc_normal_(m.data, std=.02)

    def cv_squared(self, x):
        eps = 1e-10
        if x.shape[0] == 1:
            return torch.tensor([0], device=x.device, dtype=x.dtype)
        return x.float().var() / (x.float().mean() ** 2 + eps)

    def _gates_to_load(self, gates):
        return (gates > 0).sum(0)

    def top_k_gating(self, x):
        logits = x @ self.w_gate
        # 只在激活专家中选
        mask = self.active_expert_mask.to(logits.device)
        logits = logits.masked_fill(~mask, float('-inf'))
        logits = self.softmax(logits)
        # 只在激活专家中做topk
        valid_k = min(self.k, mask.sum().item())
        top_logits, top_indices = logits.topk(valid_k, dim=1)
        top_k_logits = top_logits
        top_k_indices = top_indices
        top_k_gates = top_k_logits / (top_k_logits.sum(1, keepdim=True) + 1e-6)
        zeros = torch.zeros_like(logits, requires_grad=True)
        gates = zeros.scatter(1, top_k_indices, top_k_gates)
        load = self._gates_to_load(gates)
        return gates, load

    def forward(self, x):
        batch_size, num_patches, feature_size = x.shape
        x_flat = x.reshape(batch_size * num_patches, feature_size)
        gates, load = self.top_k_gating(x_flat)

        self.expert_activation_sum += gates.sum(
            0).detach().to(self.expert_activation_sum.device)

        importance = gates.sum(0)
        loss = self.cv_squared(importance) + self.cv_squared(load)

        dispatcher = SparseDispatcher(self.num_experts, gates)
        expert_inputs = dispatcher.dispatch(x_flat)
        expert_outputs = [self.experts[i](
            expert_inputs[i]) for i in range(self.num_experts)]

        y = x_flat + dispatcher.combine(expert_outputs)
        y = self.rmsnorm(y.view((batch_size, num_patches, feature_size)))

        return self.act(y), loss, gates


class ShapeEmbedLayer(nn.Module):
    def __init__(self, seq_len, shape_size=8, in_chans=1, embed_dim=128, stride=4):
        super().__init__()
        self.stride = stride
        # 确保num_patches至少为1
        num_patches = max(1, (seq_len - shape_size) // stride + 1)
        self.num_patches = num_patches
        self.proj = nn.Conv1d(in_chans, embed_dim,
                              kernel_size=shape_size, stride=stride)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv1d):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # 添加序列长度检查
        if x.size(2) < self.proj.kernel_size[0]:
            # 如果序列长度小于shape_size，使用0填充
            padding = self.proj.kernel_size[0] - x.size(2)
            x = F.pad(x, (0, padding), "constant", 0)
        x_out = self.proj(x).flatten(2).transpose(1, 2)
        return x_out


def coml_index(input_indx, dim):
    """计算输入索引的补集索引"""
    full_idx = torch.arange(dim, device=input_indx.device)
    mask = torch.ones(input_indx.size(0), dim,
                      dtype=torch.bool, device=input_indx.device)

    # 创建掩码，标记未选择的索引
    for i in range(input_indx.size(0)):
        # 确保索引在有效范围内
        valid_idx = input_indx[i][input_indx[i] < dim]
        mask[i, valid_idx] = False

    # 获取补集索引
    complement_idx = full_idx.expand_as(
        mask)[mask].view(input_indx.size(0), -1)
    return complement_idx


class SoftShapeNet_layer(nn.Module):
    def __init__(self, dim, num_heads=8, moe_nets=None, emb_dim=None, dropout=0.15, use_attention=1, ablation_dynamic_selection=1, ablation_moe_inception=1):
        super().__init__()
        self.emb_dim = dim
        self.num_heads = num_heads

        # 归一化层
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)

        # 多头注意力机制
        self.multihead_attn = MultiHeadAttention(
            emb_dim=dim,
            num_heads=num_heads,
            dropout=dropout
        )

        # 注意力分数生成层（用于剪枝）
        self.attn_score_proj = nn.Sequential(
            nn.Linear(dim, max(4, dim // 4)),
            nn.GELU(),
            nn.Linear(max(4, dim // 4), 1),
            nn.Sigmoid(),
        )
        self.apply(self._init_weights)

        self.dropout = nn.Dropout(p=dropout)
        self.moe = moe_nets

        # Inception模块 - 动态输出通道
        self.inception = nn.Sequential(
            InceptionModule(dim, 32),    # 输出通道为4 * 32=128
            nn.Conv1d(128, dim, 1)       # 投影回原始维度
        )
        self.apply(self._init_weights)

        self.act = nn.GELU()
        self.use_attention = use_attention
        self.ablation_dynamic_selection = ablation_dynamic_selection
        self.ablation_moe_inception = ablation_moe_inception

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x, end_depth=False, remain_ratio=1.0):
        residual = x
        moe_gates = None
        moe_loss = 0.0

        # 第一层归一化
        x = self.norm1(x)

        # 多头注意力机制可选
        if self.use_attention:
            attn_output = self.multihead_attn(x)
            attn_output = self.dropout(attn_output)  # 注意力输出正则化
            # 残差连接
            x = residual + attn_output
        else:
            # 不使用注意力，直接残差
            x = residual

        # 生成注意力分数（用于剪枝）
        attn_x_score = self.attn_score_proj(x)

        # 消融实验：基于注意力得分的动态选择与合并子序列模块
        if self.ablation_dynamic_selection and remain_ratio < 1.0:
            # 启用动态选择模块
            left_patch_tokens = math.ceil(remain_ratio * x.shape[1])
            _, left_idx = torch.topk(
                attn_x_score.squeeze(-1), left_patch_tokens, dim=1)

            # 选择保留的patch
            left_index = left_idx.unsqueeze(-1).expand(-1, -1, x.shape[2])
            left_x = torch.gather(x, dim=1, index=left_index)

            # 特征聚合：将非重要token合并为额外特征向量
            compl = coml_index(left_idx, x.shape[1]).unsqueeze(2)
            non_topk = torch.gather(
                x, dim=1, index=compl.expand(-1, -1, x.shape[2]))
            extra_token = torch.sum(non_topk, dim=1, keepdim=True)
            x = torch.cat([left_x, extra_token], dim=1)

            # 第二层处理
            residual2 = x
            x = self.norm2(x)

            # 消融实验：MoE和Inception双路径融合机制
            if self.ablation_moe_inception:
                # 启用MoE和Inception双路径融合
                # Inception处理（需要调整维度）
                incep_x = self.inception(x.permute(0, 2, 1))
                incep_x = incep_x.permute(0, 2, 1)

                # MoE处理
                temp_moe_x, _moe_loss, moe_gates = self.moe(x)
                moe_loss = _moe_loss

                # 融合所有路径
                x = residual2 + temp_moe_x + incep_x
            else:
                # 消融实验：禁用MoE和Inception，只使用残差连接
                x = residual2
        else:
            # 消融实验：禁用动态选择模块，使用全保留路径
            residual2 = x
            x = self.norm2(x)

            # 消融实验：MoE和Inception双路径融合机制
            if self.ablation_moe_inception:
                # 启用MoE和Inception双路径融合
                # Inception处理
                incep_x = self.inception(x.permute(0, 2, 1))
                incep_x = incep_x.permute(0, 2, 1)
                x = residual2 + incep_x
            else:
                # 消融实验：禁用MoE和Inception，只使用残差连接
                x = residual2

        end_attn_x_score = None
        if end_depth:
            x = self.dropout(x)
            end_attn_x_score = self.attn_score_proj(x)

        # 确保end_attn_x_score有正确的维度用于可视化
        if end_attn_x_score is not None:
            # 确保维度为 [batch, seq_len, 1]
            if end_attn_x_score.dim() == 2:
                end_attn_x_score = end_attn_x_score.unsqueeze(-1)
            elif end_attn_x_score.dim() == 1:
                end_attn_x_score = end_attn_x_score.unsqueeze(-1).unsqueeze(-1)
        else:
            # 创建全1的注意力分数作为占位符
            end_attn_x_score = torch.ones(
                x.size(0), x.size(1), 1, device=x.device)

        return self.act(x), moe_loss, end_attn_x_score, moe_gates


class SoftShapeNet(nn.Module):
    def __init__(self, seq_len, shape_size, num_channels, emb_dim, sparse_rate, depth, num_classes, num_experts=8, stride=2, dropout=0.15, augment_scale=0, augment_crop=0, augment_noise=0, use_attention=1, ablation_dynamic_selection=1, ablation_moe_inception=0):
        super().__init__()

        self.seq_len = seq_len
        self.shape_size = shape_size
        self.num_channels = num_channels
        self.emb_dim = emb_dim
        self.sparse_rate = sparse_rate
        self.depth = depth
        self.num_classes = num_classes
        self.dropout = dropout
        self.augment_scale = augment_scale
        self.augment_crop = augment_crop
        self.augment_noise = augment_noise
        self.use_attention = use_attention
        self.ablation_dynamic_selection = ablation_dynamic_selection
        self.ablation_moe_inception = ablation_moe_inception

        # 形状嵌入层
        self.shape_embed = ShapeEmbedLayer(
            seq_len=self.seq_len,
            shape_size=self.shape_size,
            in_chans=self.num_channels,
            embed_dim=self.emb_dim,
            stride=stride
        )

        # 位置嵌入
        self.pos_embed = nn.Parameter(torch.zeros(
            1, self.shape_embed.num_patches, self.emb_dim))
        self.pos_drop = nn.Dropout(p=dropout)
        self.global_dropout = nn.Dropout(p=dropout)  # 全局Dropout

        # 稀疏率设置 - 处理depth=1的情况
        if depth > 1:
            self.sparse_ratio_d = [x.item()
                                   for x in torch.linspace(0, sparse_rate, depth)]
        else:
            self.sparse_ratio_d = [sparse_rate]

        # MoE模块
        self.moe = MoE_Block(
            input_size=self.emb_dim,
            output_size=self.emb_dim,
            num_experts=num_experts,
            hidden_size=self.emb_dim,
            dropout=dropout
        )

        self.shape_blocks = nn.ModuleList([
            SoftShapeNet_layer(
                dim=self.emb_dim,
                num_heads=8,
                moe_nets=self.moe,
                emb_dim=self.emb_dim,
                dropout=dropout,
                use_attention=self.use_attention,
                ablation_dynamic_selection=self.ablation_dynamic_selection,
                ablation_moe_inception=self.ablation_moe_inception
            ) for _ in range(self.depth)
        ])

        # 分类头
        self.head = nn.Linear(self.emb_dim, self.num_classes)
        self.apply(self._init_weights)

        # 初始化权重
        trunc_normal_(self.pos_embed, std=.02)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x, num_epoch_i=100, warm_up_epoch=50):
        # 数据增强：可选高斯噪声、随机缩放和裁剪
        if self.training:
            # 1. 随机裁剪
            if self.augment_crop:
                seq_len = x.size(2)
                crop_size = random.randint(0, int(seq_len * 0.1))
                if crop_size > 0 and seq_len - crop_size > 0:
                    crop_start = random.randint(0, crop_size)
                    x = x[:, :, crop_start:crop_start + (seq_len - crop_size)]
            # 2. 随机缩放
            if self.augment_scale:
                scale_factor = 1.0 + 0.05 * torch.randn(1, device=x.device)
                x = x * scale_factor
            # 3. 高斯噪声
            if self.augment_noise:
                noise_std = 0.01 * x.std()
                noise = torch.randn_like(x) * noise_std
                x = x + noise

        # 嵌入层
        x = self.shape_embed(x)
        x = x + self.pos_embed
        x = self.pos_drop(x)
        x = self.global_dropout(x)

        moe_loss = 0.0
        d = 0

        for shape_blk in self.shape_blocks:
            # 动态稀疏率设置
            depth_remain_ratio = 1.0 - self.sparse_ratio_d[d]
            if num_epoch_i < warm_up_epoch:
                depth_remain_ratio = 1.0

            # 动态专家数量（每N轮递减激活专家数，不淘汰专家）
            if self.training and hasattr(self.moe, 'k'):
                total_active = self.moe.active_expert_mask.sum().item()
                k_now = max(1, total_active - (num_epoch_i // 2000))
                self.moe.k = min(k_now, total_active)
                # 每100轮打印专家利用率（仅fold=0时打印，避免重复）
                if num_epoch_i % 100 == 0 and num_epoch_i > 0 and getattr(self, '_print_once_flag', True):
                    activation = self.moe.expert_activation_sum.cpu().numpy()
                    total = activation.sum()
                    rates = activation / total if total > 0 else activation
                    print(f"[专家利用率] epoch={num_epoch_i}: " + ', '.join(
                        [f"E{i}:{rates[i]:.4f}" for i in range(self.moe.num_experts)]))
                    self._print_once_flag = False
                elif num_epoch_i % 100 != 0:
                    self._print_once_flag = True

            # 是否最后一层
            judge_end = (d + 1) == self.depth

            x, _temp_mloss, end_attn_x_score, moe_gates = shape_blk(
                x, end_depth=judge_end, remain_ratio=depth_remain_ratio)

            d = d + 1

            if moe_loss is None:
                moe_loss = _temp_mloss
            else:
                moe_loss = moe_loss + _temp_mloss

        # 分类预测
        instance_logits = self.head(x)
        weighted_instance_logits = instance_logits * end_attn_x_score
        cls_logits = torch.mean(weighted_instance_logits, dim=1)

        return cls_logits, moe_loss, end_attn_x_score
