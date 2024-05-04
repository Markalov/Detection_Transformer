import torch
import math
import torch.nn as nn
from torchvision.models import resnet50
from torchvision.models.resnet import ResNet50_Weights
from torch.nn import TransformerEncoder, TransformerEncoderLayer, TransformerDecoder, TransformerDecoderLayer


def modify_resnet50_backbone():
    # Load pre-trained ResNet50
    model = resnet50(weights=ResNet50_Weights.DEFAULT)
    # Rebuild the model up to the end of layer4
    backbone = nn.Sequential(*list(model.children())[:-2])  # Removes avgpool and fc
    return backbone

class DETR(nn.Module):
    def __init__(self, num_classes=10, num_queries=30):
        super(DETR, self).__init__()
        self.backbone = modify_resnet50_backbone()

        hidden_dim = 256
        self.conv = nn.Conv2d(2048, hidden_dim, 1)

        self.pos_encoder = nn.Parameter(torch.randn(468, 1, hidden_dim))

        encoder_layers = TransformerEncoderLayer(d_model=hidden_dim, nhead=8, batch_first=True)
        self.transformer_encoder = TransformerEncoder(encoder_layers, num_layers=6)

        decoder_layers = TransformerDecoderLayer(d_model=hidden_dim, nhead=8)
        self.transformer_decoder = TransformerDecoder(decoder_layers, num_layers=6)

        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        self.classification_head = nn.Linear(hidden_dim, num_classes)
        self.bbox_head = nn.Linear(hidden_dim, 4)

    # adaptive positional encoding
    def generate_positional_encoding(self, H, W, dim):
        pos_encoder = torch.zeros((H * W, 1, dim))
        position = torch.arange(0, H * W).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2) * -(math.log(10000.0) / dim))
        pos_encoder[:, 0, 0::2] = torch.sin(position * div_term)
        pos_encoder[:, 0, 1::2] = torch.cos(position * div_term)
        return pos_encoder
    
    
    def forward(self, x):
        features = self.backbone(x)  # Passing through modified backbone
        # print("Shape after backbone:", features.shape) # debug print to see the dimension of backbone output
        features = self.conv(features)
        # print("Shape after conv to reduce dimension:", features.shape) # debug print to see the dimension of conv layer which reduce input dimension of transformer
        H, W = features.shape[-2:]
        features = features.flatten(2).permute(2, 0, 1)
        # print("Shape after flatten:", features.shape) # debug print to see the dimension of shape after flatten
        # generate positional encoding and add them
        pos_encoder = self.generate_positional_encoding(H, W, features.size(2)).to(features.device)
        features += pos_encoder

        # process queries
        memory = self.transformer_encoder(features)
        queries = self.query_embed.weight.unsqueeze(1).repeat(1, x.size(0), 1)
        output = self.transformer_decoder(queries, memory)

        
        # Transpose output to [batch_size, num_queries, hidden_dim]
        output = output.permute(1, 0, 2)
        

        # Apply heads to the transposed output
        logits = self.classification_head(output)
        bboxes = self.bbox_head(output).sigmoid()
        # print("Bboxes shape:", bboxes.shape)  # Debug print to check the shape

        return logits, bboxes


