"""Rețea convoluțională pentru predicția următoarei grile."""

from torch import nn


class CellNet(nn.Module):
    """Configurează rețeaua din metadatele setului de date."""

    def __init__(self, meta, hidden=32):
        super().__init__()
        if meta["kind"] == "numeric":
            channels = 1
        else:
            channels = len(meta["states"])

        radius = meta["radius"]
        size = 2 * radius + 1
        if meta["boundary"] == "toroidal":
            padding_mode = "circular"
        else:
            padding_mode = "zeros"

        self.net = nn.Sequential(
            nn.Conv2d(
                channels, hidden, size, padding=radius, padding_mode=padding_mode
            ),
            nn.ReLU(),
            nn.Conv2d(hidden, hidden, 1),
            nn.ReLU(),
            nn.Conv2d(hidden, channels, 1),
        )

    def forward(self, x):
        """Calculează ieșirea rețelei pentru un lot de grile codificate."""
        return self.net(x)
