"""Trainable GCN and gated CNN used in the encoder ablations."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def sequence_table(sequences, device):
    vocab = {aa: i for i, aa in enumerate("ABCDEFGHIKLMNOPQRSTUVWXYZ", start=1)}
    tokens = torch.zeros(len(sequences), 1000, dtype=torch.long)
    for i, seq in enumerate(sequences):
        residues = [vocab.get(aa, 0) for aa in seq[:1000]]
        tokens[i, :len(residues)] = torch.as_tensor(residues)
    return F.one_hot(tokens, 26).transpose(1, 2).contiguous().to(device, torch.uint8)


class GatedSequence(nn.Module):
    def __init__(self):
        super().__init__()
        self.Protein_Embed = nn.Embedding(26, 128)
        for i, (inp, out) in enumerate(((1000, 32), (32, 64), (64, 96)), start=1):
            setattr(self, f"Protein_Conv{i}", nn.Conv1d(inp, out, 8))
            setattr(self, f"Protein_Gate{i}", nn.Conv1d(inp, out, 8))
        self.Protein_FC = nn.Linear(96 * 107, 128)

    def forward(self, inputs, ids):
        unique, inverse = ids.unique(return_inverse=True)
        # Contract fixed residue indicators with positional filters before applying
        # the trainable embedding. This is the same valid Conv1d over an embedded sequence.
        indicators = inputs.sequence[unique].float()
        weights = torch.cat((self.Protein_Conv1.weight, self.Protein_Gate1.weight), 0)
        weights = weights.permute(1, 0, 2).reshape(1000, 64 * 8)
        effective = (indicators @ weights).reshape(-1,26,64,8).transpose(1,2).reshape(-1,64,208)
        embedding = self.Protein_Embed.weight.unfold(-1, 8, 1).transpose(1,2).reshape(208,121)
        bias = torch.cat((self.Protein_Conv1.bias, self.Protein_Gate1.bias))
        conv, gate = (effective @ embedding + bias[None,:,None]).chunk(2, dim=1)
        out = F.relu(conv * gate.sigmoid())
        out = F.relu(self.Protein_Conv2(out) * self.Protein_Gate2(out).sigmoid())
        out = F.relu(self.Protein_Conv3(out) * self.Protein_Gate3(out).sigmoid())
        return self.Protein_FC(out.flatten(1))[inverse]


class GraphTables:
    """Padded blocks of normalized adjacency, A @ X and valid atom masks."""

    def __init__(self, path, device):
        with np.load(path, allow_pickle=False) as arrays:
            self.lookup = torch.from_numpy(arrays["lookup"]).to(device)
            self.blocks = [
                tuple(torch.from_numpy(arrays[f"{key}{i}"]).to(device)
                      for key in ("adj", "features", "mask"))
                for i in range(int(self.lookup[:, 0].max()) + 1)
            ]


class GraphRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(94,188),nn.Linear(188,282),nn.Linear(282,376)])
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.fc = nn.Sequential(nn.Linear(376,1024), nn.ReLU(), nn.Dropout(.2), nn.Linear(1024,128))

    def forward(self, inputs, ids):
        uniq, inverse = ids.unique(return_inverse=True)
        lookup = inputs.graphs.lookup[uniq]
        output = self.layers[0].weight.new_empty(len(uniq),376)
        for block, (adj, features, mask) in enumerate(inputs.graphs.blocks):
            active = (lookup[:,0] == block).nonzero(as_tuple=True)[0]
            if not len(active):
                continue
            local = lookup[active,1]
            a, x = adj[local], features[local]
            x = F.relu(self.layers[0](x))
            for layer in self.layers[1:]:
                x = F.relu(layer(a.bmm(x)))
            output[active] = x.masked_fill(~mask[local,:,None], -torch.inf).max(dim=1).values
        # The dropout mask is independently sampled for every interaction.
        return self.fc(output[inverse])
