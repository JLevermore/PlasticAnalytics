"""
Author: Dr. Joseph M Levermore Date: 09.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script defines the Spectral Long Short-Term Memory (LSTM) neural network architecture, utilising a Bidirectional Long Short-Term Memory (BiLSTM) network integrated with an additive Attention mechanism to capture complex sequential dependencies and highlight salient features within spectral data for robust classification.

1. Open Source Core (This Script) The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features) The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

Note: To access the user-friendly UI, or to utilize this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class Attention(nn.Module):
    """ Simple Additive Attention mechanism """
    def __init__(self, hidden_dim):
        super(Attention, self).__init__()
        self.attention_layer = nn.Linear(hidden_dim, 1, bias=False)
    
    def forward(self, lstm_outputs):
        attention_weights = self.attention_layer(lstm_outputs)
        attention_weights = torch.tanh(attention_weights)
        attention_weights = F.softmax(attention_weights, dim=0)
        weighted_outputs = lstm_outputs * attention_weights
        context_vector = torch.sum(weighted_outputs, dim=0)
        return context_vector, attention_weights

class SpectralLSTM(nn.Module):
    def __init__(self, num_classes, input_dim=1, hidden_dim=128, lstm_layers=2, dropout=0.3):
        super(SpectralLSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.lstm_layers = lstm_layers
        self.num_directions = 2
        
        lstm_input_dim = input_dim
        self.lstm = nn.LSTM(
            input_size=lstm_input_dim,
            hidden_size=hidden_dim,
            num_layers=lstm_layers,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0,
            batch_first=False
        )
        self.attention = Attention(hidden_dim * self.num_directions)
        self.fc = nn.Linear(hidden_dim * self.num_directions, num_classes)
        self.dropout_layer = nn.Dropout(dropout)
    
    def forward(self, x):
        x = x.squeeze(1)
        x = x.unsqueeze(2)
        x = x.permute(1, 0, 2)
        lstm_outputs, (hn, cn) = self.lstm(x)
        context_vector, attention_weights = self.attention(lstm_outputs)
        context_vector = self.dropout_layer(context_vector)
        output = self.fc(context_vector)
        return output