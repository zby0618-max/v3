import torch
import torch.nn as nn


class Frequency_filter(nn.Module):
    """Lightweight Amplitude-Phase Masker (APM)"""

    def __init__(self, shape, reduction=8): # reduction：MLP的中间维度
        # 输入的feature map的shape(B,C,H,W)
        super().__init__()
        print("#####################")

        bsz, channel, h, w = shape[0], shape[1], shape[2], shape[3]
        mask_shape = (bsz, channel, h, w)
        self.channel = channel
        self.mask_amplitude = nn.Parameter(torch.ones(mask_shape)) # 幅度掩模，初始全 1
        self.mask_phase = nn.Parameter(torch.ones(mask_shape)) # 相位掩模，初始全 1
        self.avg_pool = nn.AdaptiveAvgPool2d(1) # 作用在 相位 上的 AdaptiveAvgPool2d(1) | 输入 [B, C, H, W] → 输出 [B, C, 1, 1]

        # 用“平均相位信息”来给每个通道一个权重，那些具有更重要结构/相位模式的通道会得到更高的权值。
        self.phase_attn = nn.Sequential( # SE-block 风格 MLP： 降维 ReLU 升维 Sigmoid
            nn.Linear(channel, reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduction, channel, bias=False),
            nn.Sigmoid()
        )
        

    def forward(self, x):

        # Extract amplitude and phase information
        freq_domain = torch.fft.fftshift(torch.fft.fft2(x))
        """
        torch.fft.fft2(x)
        对最后两个维度 (H, W) 做 2D FFT
        输出是复数张量：[B, C, H, W],每个位置一个复数z=a+ib

        orch.fft.fftshift(...)
        把频域的零频率(DC 分量)从角落移到中心
        主要是为了让频谱在视觉/操作上更直观（低频在中心，高频在周边）
        """

        # 取复数的模：得到 幅度谱 amplitude：每个频率点“强度有多大”。
        amplitude = torch.abs(freq_domain)

        # 取复数的相位：得到 相位谱 phase：主要编码结构/几何信息。
        phase = torch.angle(freq_domain)

        # AM and PM

        # self.mask_amplitude / self.mask_phase 是可训练的参数，值在训练里任意飘
        # 用 torch.sigmoid(...) 把它们映射到 [0,1]
        mask_amplitude = torch.sigmoid(self.mask_amplitude)  # Constrain the value of masker to [0,1]
        mask_phase = torch.sigmoid(self.mask_phase)

        #这相当于对每个 [B, C, H, W] 的频率点 (u,v) 做一个 软门控/软过滤：“我觉得这个频率对任务有用吗？如果没用，就把它的幅度、相位压一压。”
        adjusted_amplitude = mask_amplitude * amplitude
        adjusted_phase = mask_phase * phase  # 这里把相位也乘 mask，是一种更 aggressive 的做法：


########################## 重构频谱 → IFFT 回到空间域#############################
        adjusted_freq = torch.polar(adjusted_amplitude, adjusted_phase) # 给定模长 r 与相位 theta，返回复数 z,即z = re^i(\theta)

        # 对 (H, W) 做 2D 逆 FFT
        adjusted_x = torch.fft.ifft2(torch.fft.ifftshift(adjusted_freq)).real # 把上面 fftshift 搬走的零频率再搬回到原来位置为了配合 ifft2 正确重建。

        # Channel attention
        # 用(原始的phase，不是调过的 adjusted_phase)位做通道注意力（Phase Channel Attention）
        """
self.avg_pool(phase):
        phase: [B, C, H, W]
        avg_pool → [B, C, 1, 1]
        再 .view(B, C)：变成每个 batch 一个长度为 C 的向量
        理解为：
        “每个通道的平均相位特征”。
        """
        pooled_phase = self.avg_pool(phase).view(x.size(0), self.channel)

        """
self.phase_attn(pooled_phase):
        Linear(C → reduction) → ReLU → Linear(reduction → C) → Sigmoid
        输出 phase_weights: [B, C]，每个通道一个 [0,1] 权重
        reshape 为 [B, C, 1, 1]，方便广播。
        """
        phase_weights = self.phase_attn(pooled_phase).view(x.size(0), self.channel, 1, 1)

        # phase channel weighting
        """
enhanced_x = adjusted_x * phase_weights.expand_as(x)：
    phase_weights.expand_as(x) 把 [B, C, 1, 1] 扩展成 [B, C, H, W]
    每个通道乘以一个标量权重
    也就是：用相位特征来决定每个通道保留多少。
        """
        enhanced_x = adjusted_x * phase_weights.expand_as(x)

        return enhanced_x

