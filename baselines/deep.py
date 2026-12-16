"""Deep learning baselines. Every forward returns (prediction, None) so all models share one training loop."""
import math

import torch
import torch.nn as nn
from torch.nn.utils import weight_norm

NAMES = ('GC-LSTM', 'RNN-TCN', '1D-CNN', 'BI-LSTM')


# Bi-LSTM, after Joshi et al. (2025), Frontiers in Plant Science 15, 1491493.
class BiLSTM(nn.Module):
    def __init__(self, input_size, forecast=1, hidden_size_1=128, dropout_rate=0.3):
        super().__init__()
        self.bilstm1 = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size_1,
            batch_first=True,
            bidirectional=True
        )

        self.bilstm2 = nn.LSTM(
            input_size=hidden_size_1 * 2,
            hidden_size=hidden_size_1,
            batch_first=True,
            bidirectional=True
        )

        self.dropout = nn.Dropout(dropout_rate)

        self.fc = nn.Linear(hidden_size_1 * 2, forecast)

    def forward(self, x, paddock_ids=None):
        out, _ = self.bilstm1(x)
        out, _ = self.bilstm2(out)
        last = out[:, -1, :]
        last = self.dropout(last)
        y = self.fc(last)

        return y, None


# GC-LSTM (Xu et al., 2025): one LSTM for climate, one for Modvege variables, mixed by a learned weight.
def logit(p, eps=1e-6):
    return math.log(p / (1 - p))


class GC_LSTM(nn.Module):
    def __init__(
        self,
        input_size,
        forecast,
        init_w,
        climate_encoder_size=24,
        bio_encoder_size=10,
        embed_dim=24,
        fc_hidden_size=14,
        dropout_rate=0.1,
        climate_input_size=15,
    ):
        super().__init__()
        self.forecast = forecast
        self.climate_input_size = climate_input_size
        self.bio_input_size = input_size - climate_input_size
        self.embed_dim = embed_dim

        self.climate_lstm = nn.LSTM(self.climate_input_size, climate_encoder_size, batch_first=True)
        self.bio_lstm     = nn.LSTM(self.bio_input_size,      bio_encoder_size,      batch_first=True)

        self.climate_proj = nn.Linear(climate_encoder_size, embed_dim)
        self.bio_proj     = nn.Linear(bio_encoder_size,      embed_dim)

        self.drop_climate = nn.Dropout(dropout_rate)
        self.drop_bio     = nn.Dropout(dropout_rate)
        self.act          = nn.ELU()

        self.shared_head = nn.Sequential(
            nn.Linear(embed_dim, fc_hidden_size),
            nn.Linear(fc_hidden_size, forecast),
        )

        self.alpha = nn.Parameter(torch.tensor(logit(init_w), dtype=torch.float32))

    def forward(self, x, paddock_ids = None):
        climate = x[:, :, :self.climate_input_size]
        bio     = x[:, :, self.climate_input_size:]

        c_seq, _ = self.climate_lstm(climate)
        b_seq, _ = self.bio_lstm(bio)

        c_feat = self.drop_climate(self.act(self.climate_proj(c_seq[:, -1, :])))
        b_feat = self.drop_bio(self.act(self.bio_proj(b_seq[:, -1, :])))

        y_c = self.shared_head(c_feat)
        y_b = self.shared_head(b_feat)

        w = torch.sigmoid(self.alpha)
        out = w * y_c + (1.0 - w) * y_b
        return out, None


# 1D-CNN, after Srivastava et al. (2022), Scientific Reports 12, 3215.
class MultiChannelClimateCNN(nn.Module):
    def __init__(self,
                 in_channels=15,
                 forecast=1,
                 out_channels_1=16,
                 out_channels_2=32,
                 out_channels_3=48,
                 kernel_size=3,
                 fc_hidden_size=24,
                 dropout_rate=0.15):
        super(MultiChannelClimateCNN, self).__init__()

        self.cnn_features = nn.Sequential(
            nn.Conv1d(in_channels=in_channels, out_channels=out_channels_1,
                      kernel_size=kernel_size, stride=1, padding='same'),
            nn.ReLU(),
            nn.Conv1d(in_channels=out_channels_1, out_channels=out_channels_2,
                      kernel_size=kernel_size, stride=1, padding='same'),
            nn.ReLU(),
            nn.Conv1d(in_channels=out_channels_2, out_channels=out_channels_3,
                      kernel_size=kernel_size, stride=1, padding='same'),
            nn.ReLU(),

            nn.AdaptiveAvgPool1d(1),
            nn.Flatten()
        )

        self.final_fc = nn.Sequential(
            nn.Linear(out_channels_3, fc_hidden_size),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(fc_hidden_size, forecast)
        )

    def forward(self, x, paddock_ids=None):
        x = x.transpose(1, 2)
        return self.final_fc(self.cnn_features(x)), None


# RNN-TCN, after Gong et al. (2021), Sensors 21, 4537; pooling replaces the flatten layer so the window length can vary.
class DilatedCausalResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation, dropout=0.2):
        super(DilatedCausalResidualBlock, self).__init__()

        self.conv1 = weight_norm(nn.Conv1d(in_channels, out_channels, kernel_size,
                                           stride=1, padding='same', dilation=dilation))
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = weight_norm(nn.Conv1d(out_channels, out_channels, kernel_size,
                                           stride=1, padding='same', dilation=dilation))
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(self.conv1, self.relu1, self.dropout1,
                                 self.conv2, self.relu2, self.dropout2)

        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.net(x)

        padding_to_chomp = out.size(-1) - x.size(-1)
        if padding_to_chomp > 0:
            out = out[:, :, :-padding_to_chomp]

        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class RNN_TCN(nn.Module):
    def __init__(self,
                 in_features=15,
                 lstm_hidden=32,
                 tcn_channels=[32, 32],
                 kernel_size=2,
                 fc_hidden=16,
                 dropout=0.2):
        super(RNN_TCN, self).__init__()

        self.lstm = nn.LSTM(input_size=in_features,
                            hidden_size=lstm_hidden,
                            num_layers=1,
                            batch_first=True)

        tcn_layers = []
        in_ch = lstm_hidden
        for i, out_ch in enumerate(tcn_channels):
            dilation = 2 ** i
            tcn_layers.append(
                DilatedCausalResidualBlock(in_ch, out_ch, kernel_size, dilation, dropout)
            )
            in_ch = out_ch

        self.tcn = nn.Sequential(*tcn_layers)

        self.pool = nn.AdaptiveAvgPool1d(1)
        self.flatten = nn.Flatten()

        self.fc_block = nn.Sequential(
            nn.Linear(tcn_channels[-1], fc_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden, 1)
        )

    def forward(self, x, paddock_ids=None):
        out, _ = self.lstm(x)
        out = self.tcn(out.transpose(1, 2))
        return self.fc_block(self.flatten(self.pool(out))), None


def build(name, cfg, input_dim):
    """Network `name` with the settings selected for dataset `cfg`."""
    if name == 'BI-LSTM':
        return BiLSTM(input_size=input_dim, forecast=1, **cfg['bilstm'])
    if name == 'GC-LSTM':
        return GC_LSTM(input_size=input_dim, forecast=1, **cfg['gc_lstm'])
    if name == '1D-CNN':
        return MultiChannelClimateCNN(in_channels=input_dim, forecast=1, **cfg['cnn'])
    if name == 'RNN-TCN':
        return RNN_TCN(in_features=input_dim, **cfg['rnn_tcn'])
    raise ValueError(name)
