"""reteaua convolutionala care ghiceste grila de la pasul urmator.

- raza r: r straturi mici de 3x3 unul dupa altul (doua straturi vad 5x5, trei vad 7x7)
- automate 1d (o singura linie): straturi de 1x3 in loc de 3x3
- raza 0: un singur strat de 1x1 (vede doar celula, folosit la experimentul de control)
- global_view: fiecare celula primeste si media pe toata grila (pentru schelling, ecosistem)
"""

import torch
from torch import nn


def channel_count(meta):
    """cate canale are grila: unul pe stare, sau unul singur la grilele numerice"""
    if meta["kind"] == "numeric":
        return 1
    return len(meta["states"])


def is_one_dimensional(meta):
    """true daca grila are o singura linie (rule 30, traffic)"""
    if "grid_size" not in meta:
        return False
    return meta["grid_size"][0] == 1


def uses_global_view(meta):
    """true daca reteaua trebuie sa vada si media pe toata grila"""
    if "global_view" not in meta:
        return False
    return meta["global_view"]


def local_layers(meta, channels, hidden):
    """straturile care se uita la vecini; la final fiecare celula a vazut raza ceruta"""
    if meta["boundary"] == "toroidal":
        padding_mode = "circular"
    else:
        padding_mode = "zeros"
    if is_one_dimensional(meta):
        kernel_size = (1, 3)
        padding = (0, 1)
    else:
        kernel_size = (3, 3)
        padding = (1, 1)

    layers = nn.Sequential()
    if meta["radius"] == 0:
        layers.append(nn.Conv2d(channels, hidden, 1))
        layers.append(nn.ReLU())
        return layers
    for layer in range(meta["radius"]):
        if layer == 0:
            in_channels = channels
        else:
            in_channels = hidden
        layers.append(nn.Conv2d(in_channels, hidden, kernel_size,
                                padding=padding, padding_mode=padding_mode))
        layers.append(nn.ReLU())
    return layers


class CellNet(nn.Module):
    """reteaua se configureaza singura din meta-ul setului de date"""

    def __init__(self, meta, hidden=32):
        super().__init__()
        channels = channel_count(meta)
        self.global_view = uses_global_view(meta)
        self.net = local_layers(meta, channels, hidden)
        if self.global_view:
            head_channels = 2 * hidden
        else:
            head_channels = hidden
        self.head = nn.Sequential(
            nn.Conv2d(head_channels, hidden, 1),
            nn.ReLU(),
            nn.Conv2d(hidden, channels, 1),
        )

    def forward(self, x):
        """calculeaza iesirea retelei pentru un lot de grile codificate"""
        local = self.net(x)                                     # (N, hidden, H, W)
        if self.global_view:
            average = local.mean(dim=(2, 3), keepdim=True)      # (N, hidden, 1, 1)
            everywhere = average.expand(local.shape)            # aceeasi medie la fiecare celula
            local = torch.cat([local, everywhere], dim=1)       # (N, 2*hidden, H, W)
        return self.head(local)
