"""The PyTorch network, for exporting to ONNX (src/training/export_onnx.py).

Same layout as in src/training/train_transformer.py, so its saved state dict loads as is.
The API itself runs the exported ONNX model and does not need PyTorch.
"""
from torch import nn
from transformers import AutoModel


class RelevanceAndEntities(nn.Module):
    def __init__(self, config, n_tags):
        super().__init__()
        self.encoder = AutoModel.from_config(config, add_pooling_layer=False)
        h = config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.relevance = nn.Linear(h, 2)
        self.entities = nn.Linear(h, n_tags)

    def forward(self, ids, am):
        x = self.encoder(input_ids=ids, attention_mask=am).last_hidden_state
        return self.relevance(x[:, 0]), self.entities(x)
