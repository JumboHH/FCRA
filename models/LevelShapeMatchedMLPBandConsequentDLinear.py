import torch
import torch.nn as nn

from models.LevelShapeFuzzyBandConsequentDLinear import Model as BaseModel


class Model(BaseModel):
    """Parameter-matched non-fuzzy allocator for the FiBRA comparison.

    The LevelShape decomposition, seven descriptors, band-channel role bias,
    and consequent heads are identical to FiBRA. Only the two Gaussian
    antecedents are replaced by a band-channel-specific 7-3-1 MLP.

    Per band-channel, both allocators contain exactly 29 parameters:
      FiBRA: 2 * 7 centers + 2 * 7 widths + 1 role bias.
      MLP:   7 * 3 + 3 + 3 + 1 + 1 role bias.
    """

    def __init__(self, configs):
        super().__init__(configs)
        hidden = 3

        # Remove the unused Gaussian antecedent parameters inherited from
        # FiBRA so the reported parameter count is genuinely matched.
        del self.fuzzy_centers
        del self.fuzzy_log_widths

        shape = (self.bands, self.channels)
        self.mlp_weight_in = nn.Parameter(
            torch.empty(*shape, self.descriptor_dim, hidden)
        )
        self.mlp_bias_in = nn.Parameter(torch.zeros(*shape, hidden))
        self.mlp_weight_out = nn.Parameter(torch.empty(*shape, hidden))
        self.mlp_bias_out = nn.Parameter(torch.zeros(*shape))

        nn.init.xavier_uniform_(self.mlp_weight_in)
        nn.init.xavier_uniform_(self.mlp_weight_out.unsqueeze(-2))

    def allocation(self, x, bands):
        if self.mode == "static":
            allocation = torch.sigmoid(
                torch.linspace(
                    -2.0, 2.0, self.bands, device=x.device, dtype=x.dtype
                )
            )
            return allocation[None, :, None].expand(
                x.shape[0], -1, self.channels
            )

        descriptor = (
            self.global_descriptor(x)
            if self.mode == "global"
            else self.descriptor(bands, x)
        )
        descriptor = torch.tanh(descriptor)
        hidden = torch.einsum(
            "bkcd,kcdh->bkch", descriptor, self.mlp_weight_in
        )
        hidden = torch.nn.functional.gelu(hidden + self.mlp_bias_in)
        logits = (
            hidden * self.mlp_weight_out[None]
        ).sum(dim=-1) + self.mlp_bias_out[None]
        return torch.sigmoid(logits + self.role_bias)
