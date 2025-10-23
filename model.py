import torch
import torch.nn as nn
from transformers import DistilBertModel

class CustomDistilBERTBiLSTM(nn.Module):
    def __init__(self, hidden_dim=128, dropout=0.3):
        super(CustomDistilBERTBiLSTM, self).__init__()
        self.distilbert = DistilBertModel.from_pretrained("distilbert-base-uncased")
        self.lstm = nn.LSTM(768, hidden_dim, batch_first=True, bidirectional=True)
        self.attention = nn.Linear(hidden_dim * 2, 1)  # ✅ Match saved model
        self.fc = nn.Linear(hidden_dim * 2, 3)         # 3-class sentiment classification
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids, attention_mask):
        outputs = self.distilbert(input_ids=input_ids, attention_mask=attention_mask)
        hidden_states = outputs.last_hidden_state
        lstm_out, _ = self.lstm(hidden_states)
        attention_weights = torch.softmax(self.attention(lstm_out).squeeze(-1), dim=1)
        context_vector = torch.sum(attention_weights.unsqueeze(-1) * lstm_out, dim=1)
        output = self.dropout(context_vector)
        return self.fc(output)
