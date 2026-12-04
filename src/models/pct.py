"""Point Cloud Transformer (PCT) classifier (Guo et al., 2021)."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch3d.ops import knn_gather, knn_points, sample_farthest_points


def gather_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather features at `idx` from `(B, N, C)` -> `(B, S, C)`."""
    channels = points.shape[-1]
    idx_expanded = idx.unsqueeze(-1).expand(-1, -1, channels)
    return torch.gather(points, 1, idx_expanded)


def sample_and_group(
    npoint: int, nsample: int, xyz: torch.Tensor, points: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """FPS-downsample to `npoint` centers and group `nsample` nearest neighbors."""
    new_xyz, fps_idx = sample_farthest_points(xyz, K=npoint)
    new_points_center = gather_points(points, fps_idx)

    _, idx, _ = knn_points(new_xyz, xyz, K=nsample, return_nn=False)
    grouped_points = knn_gather(points, idx)

    new_points = torch.cat(
        [
            grouped_points,
            new_points_center.unsqueeze(2).expand(-1, -1, nsample, -1),
        ],
        dim=-1,
    )
    return new_xyz, new_points


class Local_op(nn.Module):
    """Reduce a local neighborhood `(B, npoint, nsample, D)` to `(B, out_channels, npoint)`."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.bn2 = nn.BatchNorm1d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, s, d = x.size()
        x = x.permute(0, 1, 3, 2).reshape(-1, d, s)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.adaptive_max_pool1d(x, 1).view(b * n, -1)
        return x.reshape(b, n, -1).permute(0, 2, 1)


class SA_Layer(nn.Module):
    """Offset-Attention layer with double-normalized attention map."""

    def __init__(self, channels: int):
        super().__init__()
        self.q_conv = nn.Conv1d(channels, channels // 4, 1, bias=False)
        self.k_conv = nn.Conv1d(channels, channels // 4, 1, bias=False)
        self.q_conv.weight = self.k_conv.weight
        self.v_conv = nn.Conv1d(channels, channels, 1)
        self.trans_conv = nn.Conv1d(channels, channels, 1)
        self.after_norm = nn.BatchNorm1d(channels)
        self.act = nn.ReLU()
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q = self.q_conv(x).permute(0, 2, 1)
        x_k = self.k_conv(x)
        x_v = self.v_conv(x)

        energy = torch.bmm(x_q, x_k)
        attention = self.softmax(energy)
        attention = attention / (1e-9 + attention.sum(dim=1, keepdim=True))

        x_r = torch.bmm(x_v, attention)
        x_r = self.act(self.after_norm(self.trans_conv(x - x_r)))
        return x + x_r


class Point_Transformer_Last(nn.Module):
    """Stack of 4 Offset-Attention layers with multi-scale feature concatenation."""

    def __init__(self, channels: int = 256):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm1d(channels)
        self.bn2 = nn.BatchNorm1d(channels)
        self.sa1 = SA_Layer(channels)
        self.sa2 = SA_Layer(channels)
        self.sa3 = SA_Layer(channels)
        self.sa4 = SA_Layer(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x1 = self.sa1(x)
        x2 = self.sa2(x1)
        x3 = self.sa3(x2)
        x4 = self.sa4(x3)
        return torch.cat((x1, x2, x3, x4), dim=1)


class PCTCls(nn.Module):
    """Full PCT classifier: `(B, N, 3)` -> `(B, num_classes)`."""

    def __init__(self, num_classes: int, npoint1: int = 512, npoint2: int = 256, nsample: int = 32):
        super().__init__()
        self.npoint1, self.npoint2, self.nsample = npoint1, npoint2, nsample

        self.conv1 = nn.Conv1d(3, 64, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(64, 64, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(64)

        self.gather_local_0 = Local_op(in_channels=128, out_channels=128)
        self.gather_local_1 = Local_op(in_channels=256, out_channels=256)
        self.pt_last = Point_Transformer_Last(channels=256)

        self.conv_fuse = nn.Sequential(
            nn.Conv1d(1280, 1024, kernel_size=1, bias=False),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(negative_slope=0.2),
        )

        self.linear1 = nn.Linear(1024, 512, bias=False)
        self.bn6 = nn.BatchNorm1d(512)
        self.dp1 = nn.Dropout(p=0.5)
        self.linear2 = nn.Linear(512, 256)
        self.bn7 = nn.BatchNorm1d(256)
        self.dp2 = nn.Dropout(p=0.5)
        self.linear3 = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xyz = x
        batch_size = x.shape[0]

        feat = x.permute(0, 2, 1)
        feat = F.relu(self.bn1(self.conv1(feat)))
        feat = F.relu(self.bn2(self.conv2(feat)))
        feat = feat.permute(0, 2, 1)

        new_xyz, new_feat = sample_and_group(self.npoint1, self.nsample, xyz, feat)
        feature_0 = self.gather_local_0(new_feat)

        feature_0_pts = feature_0.permute(0, 2, 1)
        new_xyz, new_feat = sample_and_group(self.npoint2, self.nsample, new_xyz, feature_0_pts)
        feature_1 = self.gather_local_1(new_feat)

        x = self.pt_last(feature_1)
        x = torch.cat([x, feature_1], dim=1)
        x = self.conv_fuse(x)

        x = torch.max(x, dim=2)[0].view(batch_size, -1)

        x = F.leaky_relu(self.bn6(self.linear1(x)), negative_slope=0.2)
        x = self.dp1(x)
        x = F.leaky_relu(self.bn7(self.linear2(x)), negative_slope=0.2)
        x = self.dp2(x)
        return self.linear3(x)
