import torch
import torch.nn as nn
import torch.nn.functional as F

from layers.Autoformer_EncDec import series_decomp


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.channels = configs.enc_in
        self.individual = getattr(configs, "individual", False)
        self.mode = getattr(configs, "nested_band_mode", "band")
        self.ablation = getattr(configs, "fibra_ablation", "full")
        valid_ablations = {
            "full", "no_allocation", "static_prior", "shared_allocation",
            "no_last_level", "single_band", "bias_only",
            "fixed_antecedent", "shuffled_descriptors", "hard_assignment",
            "no_prior",
        }
        if self.ablation not in valid_ablations:
            raise ValueError(f"Unknown FiBRA ablation: {self.ablation}")
        kernels = getattr(configs, "nested_band_kernels", "13,25,49")
        if isinstance(kernels, str):
            kernels = [int(value) for value in kernels.split(",")]
        if len(kernels) != 3 or any(value <= 0 or value % 2 == 0 for value in kernels):
            raise ValueError("nested_band_kernels must contain three positive odd kernels")
        if self.mode not in {"static", "global", "band", "band_mono"}:
            raise ValueError("nested_band_mode must be static, global, band, or band_mono")
        if self.individual:
            raise ValueError("LevelShapeFuzzyBandConsequentDLinear uses shared heads only")

        self.bands = 1 if self.ablation == "single_band" else 4
        self.decompositions = nn.ModuleList(
            [] if self.bands == 1 else [series_decomp(value) for value in kernels]
        )
        self.descriptor_dim = 7

        shape = (self.bands, self.channels, 2, self.descriptor_dim)
        centers = torch.zeros(shape)
        centers[:, :, 0] = -0.5
        centers[:, :, 1] = 0.5
        self.fuzzy_centers = nn.Parameter(centers)
        self.fuzzy_log_widths = nn.Parameter(torch.zeros(shape))
        initial_bias = (
            torch.zeros(1) if self.bands == 1
            else torch.linspace(-2.0, 2.0, self.bands)
        )
        self.role_bias = nn.Parameter(
            initial_bias[:, None].repeat(1, self.channels))
        if self.ablation == "fixed_antecedent":
            self.fuzzy_centers.requires_grad_(False)
            self.fuzzy_log_widths.requires_grad_(False)
        if self.ablation == "no_prior":
            self.role_bias.requires_grad_(False)
        self._last_allocation = None

        self.Linear_Seasonal = nn.ModuleList([
            nn.Linear(self.seq_len, self.pred_len) for _ in range(self.bands)
        ])
        self.Linear_Trend = nn.ModuleList([
            nn.Linear(self.seq_len, self.pred_len) for _ in range(self.bands)
        ])
        for head in list(self.Linear_Seasonal) + list(self.Linear_Trend):
            head.weight = nn.Parameter(
                torch.ones(self.pred_len, self.seq_len) / self.seq_len)

    def nested_bands(self, x):
        if self.bands == 1:
            return x[:, None]
        trends = [decomposition(x)[1] for decomposition in self.decompositions]
        return torch.stack([
            x - trends[0],
            trends[0] - trends[1],
            trends[1] - trends[2],
            trends[2],
        ], dim=1)

    def descriptor(self, values, x):
        eps = 1e-6
        energy = values.square().mean(dim=2).clamp_min(eps)
        total_energy = x.square().mean(dim=1).clamp_min(eps)
        energy_share = energy / total_energy[:, None]
        low_energy = energy[:, -1:].clamp_min(eps)
        relative_low = torch.log(energy / low_energy)

        centered = values - values.mean(dim=2, keepdim=True)
        lag_features = []
        for lag in (1, 6, 12, 24):
            left, right = centered[:, :, lag:], centered[:, :, :-lag]
            lag_features.append(
                (left * right).mean(dim=2) /
                (left.square().mean(dim=2).sqrt() *
                 right.square().mean(dim=2).sqrt()).clamp_min(eps))
        periodic = torch.stack(lag_features[1:], dim=-1).abs().max(dim=-1).values
        early, late = torch.tensor_split(values, 2, dim=2)
        stability = (
            torch.log(early.square().mean(dim=2).clamp_min(eps)) -
            torch.log(late.square().mean(dim=2).clamp_min(eps))
        ).abs()
        return torch.stack([
            torch.log(energy),
            torch.log(energy_share.clamp_min(eps)),
            periodic,
            relative_low,
            lag_features[0],
            lag_features[1],
            stability,
        ], dim=-1)

    def global_descriptor(self, x):
        repeated = x[:, None].expand(-1, self.bands, -1, -1)
        return self.descriptor(repeated, x)

    def allocation(self, x, bands):
        if self.mode == "static" or self.ablation == "static_prior":
            logits = (
                torch.zeros(1, device=x.device, dtype=x.dtype)
                if self.bands == 1
                else torch.linspace(
                    -2.0, 2.0, self.bands, device=x.device, dtype=x.dtype)
            )
            allocation = torch.sigmoid(logits)
            return allocation[None, :, None].expand(x.shape[0], -1, self.channels)
        if self.ablation == "bias_only":
            return torch.sigmoid(self.role_bias)[None].expand(x.shape[0], -1, -1)
        descriptor = (
            self.global_descriptor(x) if self.mode == "global"
            else self.descriptor(bands, x)
        )
        descriptor = torch.tanh(descriptor)
        if self.ablation == "shuffled_descriptors" and descriptor.shape[0] > 1:
            descriptor = torch.roll(descriptor, shifts=1, dims=0)
        widths = F.softplus(self.fuzzy_log_widths) + 1e-4
        distance = 0.5 * (
            (descriptor[:, :, :, None] - self.fuzzy_centers[None])
            / widths[None]
        ).square().mean(dim=-1)
        roles = F.softmax(-distance, dim=-1)[..., 1]
        prior = 0.0 if self.ablation == "no_prior" else self.role_bias
        allocation = torch.sigmoid(
            torch.logit(roles.clamp(1e-5, 1 - 1e-5)) + prior)
        if self.ablation == "shared_allocation":
            allocation = allocation.mean(dim=2, keepdim=True).expand(-1, -1, self.channels)
        if self.ablation == "hard_assignment":
            hard = (allocation >= 0.5).to(allocation.dtype)
            allocation = hard + allocation - allocation.detach()
        return allocation

    def auxiliary_loss(self):
        if self._last_allocation is None or self.mode != "band_mono":
            return self.role_bias.new_zeros(())
        violation = F.relu(
            self._last_allocation[:, :-1] - self._last_allocation[:, 1:])
        return violation.square().mean()

    def apply_shared_head(self, head, values):
        return head(values.permute(0, 2, 1)).permute(0, 2, 1)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        level = (
            torch.zeros_like(x_enc[:, -1:, :])
            if self.ablation == "no_last_level"
            else x_enc[:, -1:, :]
        )
        residual = x_enc - level
        bands = self.nested_bands(residual)
        allocation = (
            None if self.ablation == "no_allocation"
            else self.allocation(residual, bands)
        )
        self._last_allocation = allocation

        outputs = []
        for band in range(self.bands):
            values = bands[:, band]
            if allocation is None:
                outputs.append(
                    self.apply_shared_head(self.Linear_Trend[band], values))
                continue
            role = allocation[:, band].unsqueeze(1)
            trend = role * values
            seasonal = (1.0 - role) * values
            outputs.append(
                self.apply_shared_head(self.Linear_Trend[band], trend) +
                self.apply_shared_head(self.Linear_Seasonal[band], seasonal)
            )
        residual_forecast = torch.stack(outputs, dim=0).sum(dim=0)
        return residual_forecast[:, -self.pred_len:] + level
