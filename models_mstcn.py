import torch
import torch.nn as nn
import torch.nn.functional as F


class DilatedResidualLayer(nn.Module):
    def __init__(self, channels, dilation, dropout):
        super().__init__()
        self.conv_dil = nn.Conv1d(
            channels, channels,
            kernel_size=3,
            padding=dilation,
            dilation=dilation
        )
        self.conv_1x1 = nn.Conv1d(channels, channels, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = F.relu(self.conv_dil(x))
        out = self.conv_1x1(out)
        out = self.dropout(out)
        return x + out


class SingleStageTCN(nn.Module):
    def __init__(self, in_dim, channels, num_classes, layers, dropout):
        super().__init__()
        self.inp = nn.Conv1d(in_dim, channels, kernel_size=1)

        self.layers = nn.ModuleList([
            DilatedResidualLayer(
                channels,
                dilation=2 ** i,
                dropout=dropout
            )
            for i in range(layers)
        ])

        self.out = nn.Conv1d(channels, num_classes, kernel_size=1)

    def forward(self, x):
        # x: [B,T,D] → [B,D,T]
        x = x.transpose(1, 2)

        out = self.inp(x)

        for layer in self.layers:
            out = layer(out)

        out = self.out(out)      # [B,C,T]
        out = out.transpose(1, 2)  # [B,T,C]

        return out


class MSTCN(nn.Module):
    """
    Clean MS-TCN
    """
    def __init__(
        self,
        in_dim,
        num_classes=7,
        stages=5,
        channels=128,
        layers=12,
        dropout=0.3
    ):
        super().__init__()

        self.stage1 = SingleStageTCN(
            in_dim,
            channels,
            num_classes,
            layers,
            dropout
        )

        self.stages = nn.ModuleList([
            SingleStageTCN(
                num_classes,
                channels,
                num_classes,
                layers,
                dropout
            )
            for _ in range(stages - 1)
        ])

    def forward(self, x, mask=None):
        outputs = []

        out = self.stage1(x)
        outputs.append(out)

        for stage in self.stages:
            out = stage(F.softmax(out, dim=-1))
            outputs.append(out)

        return outputs