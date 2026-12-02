from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, visual
from utils.metrics import metric
import torch
import torch.nn as nn
from torch import optim
from torch.optim import lr_scheduler
import os
import time
import warnings
import numpy as np
from torch.utils.data import DataLoader
from utils.dtw_metric import dtw, accelerated_dtw
from utils.augmentation import run_augmentation, run_augmentation_single
import json
import platform
import sys
from datetime import datetime, timezone

warnings.filterwarnings('ignore')


class Exp_Long_Term_Forecast(Exp_Basic):
    def __init__(self, args):
        super(Exp_Long_Term_Forecast, self).__init__(args)

    def _build_model(self):
        model = self.model_dict[self.args.model](self.args).float()

        if self.args.model == 'RelativeRegretFuzzyDLinear':
            if not self.args.u4_expert_checkpoint:
                raise ValueError(
                    'RelativeRegretFuzzyDLinear requires --u4_expert_checkpoint')
            state = torch.load(
                self.args.u4_expert_checkpoint, map_location='cpu')
            incompatible = model.load_state_dict(state, strict=False)
            allowed_missing = {
                name for name in incompatible.missing_keys
                if name.startswith(('regret_router.', 'regret_channel_bias'))
            }
            if set(incompatible.missing_keys) != allowed_missing:
                raise ValueError(
                    'Unexpected missing U4 tensors: {}'.format(
                        incompatible.missing_keys))
            model.freeze_pretrained_components()
            print('Loaded and froze U3 structural experts from {}'.format(
                self.args.u4_expert_checkpoint))

        if (
            self.args.model == 'FuzzyDecompDLinear' and
            self.args.fuzzy_decomp_stage1_checkpoint
        ):
            model.load_state_dict(torch.load(
                self.args.fuzzy_decomp_stage1_checkpoint, map_location='cpu'),
                strict=False)
            print('Loaded FuzzyDecomp stage 1 from {}'.format(
                self.args.fuzzy_decomp_stage1_checkpoint))
            if self.args.fuzzy_decomp_reliability_reset >= 0:
                probability = min(max(
                    self.args.fuzzy_decomp_reliability_reset, 1e-4), 1.0 - 1e-4)
                with torch.no_grad():
                    model.reliability_logit.fill_(
                        torch.logit(torch.tensor(probability)).item())
                print('Reset FuzzyDecomp reliability to {}'.format(probability))

        if (
            self.args.model == 'FuzzyDecompDLinear' and
            self.args.fuzzy_decomp_basic_checkpoint
        ):
            state = torch.load(
                self.args.fuzzy_decomp_basic_checkpoint, map_location='cpu')
            incompatible = model.load_state_dict(state, strict=False)
            unexpected = [
                name for name in incompatible.unexpected_keys
                if name not in {'endpoint_prior_initialized'}
            ]
            if unexpected:
                raise ValueError(
                    'Unexpected Basic Fuzzy checkpoint tensors: {}'.format(
                        ', '.join(unexpected)))
            print('Loaded Basic Fuzzy initialization from {}'.format(
                self.args.fuzzy_decomp_basic_checkpoint))

        if (
            self.args.model == 'FuzzyDecompDLinear' and
            self.args.fuzzy_decomp_rho_mode == 'fixed_robust'
        ):
            if not self.args.fuzzy_decomp_robust_rho_path:
                raise ValueError('fixed_robust requires fuzzy_decomp_robust_rho_path')
            with open(self.args.fuzzy_decomp_robust_rho_path) as handle:
                robust = json.load(handle)
            values = torch.tensor(
                robust['rho_robust_per_channel'], dtype=model.robust_reliability.dtype)
            if values.shape != model.robust_reliability.shape:
                raise ValueError(
                    'Robust rho shape {} does not match {}'.format(
                        tuple(values.shape), tuple(model.robust_reliability.shape)))
            model.robust_reliability.copy_(values)
            print('Loaded fixed robust rho from {}'.format(
                self.args.fuzzy_decomp_robust_rho_path))

        if self.args.model == 'TSKDLinear' and self.args.fuzzy_base_checkpoint:
            base_state = torch.load(self.args.fuzzy_base_checkpoint, map_location='cpu')
            loaded_base = [name for name in base_state if name.startswith('Linear_')]
            if not loaded_base:
                raise ValueError('fuzzy_base_checkpoint does not contain DLinear base parameters')
            if model.individual and 'Linear_Seasonal.weight' in base_state:
                with torch.no_grad():
                    for channel in range(model.channels):
                        model.Linear_Seasonal[channel].weight.copy_(base_state['Linear_Seasonal.weight'])
                        model.Linear_Seasonal[channel].bias.copy_(base_state['Linear_Seasonal.bias'])
                        model.Linear_Trend[channel].weight.copy_(base_state['Linear_Trend.weight'])
                        model.Linear_Trend[channel].bias.copy_(base_state['Linear_Trend.bias'])
                loaded_base = [
                    'Linear_Seasonal.* x{}'.format(model.channels),
                    'Linear_Trend.* x{}'.format(model.channels),
                ]
            else:
                model.load_state_dict(base_state, strict=False)
            print('Loaded DLinear base from {}'.format(self.args.fuzzy_base_checkpoint))
            if model.operator_mixture:
                model.initialize_operator_from_base()
                print('Initialized {} complete fuzzy DLinear operators'.format(
                    model.K))
            if (
                model.manifold_rank and
                self.args.fuzzy_manifold_checkpoint
            ):
                manifold_state = torch.load(
                    self.args.fuzzy_manifold_checkpoint,
                    map_location='cpu',
                )
                model.initialize_manifold_from_state(
                    manifold_state,
                    copy_antecedent=self.args.fuzzy_manifold_copy_antecedent,
                )
                print(
                    'Initialized rank-{} operator manifold from {}'.format(
                        model.manifold_rank,
                        self.args.fuzzy_manifold_checkpoint,
                    )
                )
            if self.args.fuzzy_reset_local:
                with torch.no_grad():
                    for name, parameter in model.named_parameters():
                        if name.startswith(('delta_', 'shared_delta_')):
                            parameter.zero_()
                print('Reset fuzzy local consequents')
            if self.args.fuzzy_freeze_base:
                for name, parameter in model.named_parameters():
                    if name.startswith('Linear_'):
                        parameter.requires_grad = False
                print('Frozen {} DLinear base tensors'.format(len(loaded_base)))
            if self.args.fuzzy_hybrid_ridge:
                if not (
                    model.individual and model.hierarchical and
                    model.center_delta and not model.consequent_rank
                ):
                    raise ValueError(
                        'fuzzy_hybrid_ridge currently requires individual, '
                        'hierarchical, centered full-rule consequents')
                if any([
                    model.channel_routing,
                    model.horizon_segments > 1,
                    model.global_adaptation,
                    model.selective_adapter,
                    model.adaptive_decomposition,
                    model.normalize_residual,
                ]):
                    raise ValueError(
                        'fuzzy_hybrid_ridge requires the core sample-routed '
                        'TSKDLinear mechanism without auxiliary adapters')
                frozen_consequents = 0
                for name, parameter in model.named_parameters():
                    if name.startswith(('delta_', 'shared_delta_')):
                        parameter.requires_grad = False
                        frozen_consequents += 1
                print('Hybrid ridge controls {} consequent tensors'.format(
                    frozen_consequents))
            if self.args.fuzzy_freeze_global:
                frozen_global = 0
                for name, parameter in model.named_parameters():
                    if name.startswith('global_'):
                        parameter.requires_grad = False
                        frozen_global += 1
                print('Frozen {} global DLinear adaptation tensors'.format(
                    frozen_global))
            if model.decomposition_only:
                decomposition_prefixes = (
                    'fuzzy_centers',
                    'fuzzy_log_sigma',
                    'descriptor_norm.',
                    'scale_membership_logits',
                )
                trainable = []
                for name, parameter in model.named_parameters():
                    parameter.requires_grad = name.startswith(
                        decomposition_prefixes)
                    if parameter.requires_grad:
                        trainable.append(name)
                print(
                    'Decomposition-only trainable tensors: {}'.format(
                        ', '.join(trainable)))

        if (
            self.args.model == 'FuzzyDecompDLinear' and
            getattr(self.args, 'fuzzy_decomp_freeze_antecedent', False)
        ):
            frozen = 0
            for name, parameter in model.named_parameters():
                if name.startswith((
                    'fuzzy_centers',
                    'fuzzy_log_widths',
                    'fuzzy_metric_tril',
                )):
                    parameter.requires_grad = False
                    frozen += 1
            print('Frozen {} fuzzy decomposition antecedent tensors'.format(frozen))

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _initialize_identifiable_operator(self, train_loader):
        model = self.model.module if isinstance(
            self.model, nn.DataParallel) else self.model
        if not (
            self.args.model == 'TSKDLinear' and
            model.identifiable_operator
        ):
            return
        if not self.args.fuzzy_core_checkpoint:
            raise ValueError(
                'identifiable operator requires fuzzy_core_checkpoint')
        state = torch.load(
            self.args.fuzzy_core_checkpoint, map_location='cpu')
        own_state = model.state_dict()
        with torch.no_grad():
            for name in [
                'fuzzy_centers',
                'fuzzy_log_sigma',
                'descriptor_norm.weight',
                'descriptor_norm.bias',
            ]:
                if name in state and own_state[name].shape == state[name].shape:
                    own_state[name].copy_(state[name])
        memberships = []
        model.eval()
        with torch.no_grad():
            for batch_x, _, batch_x_mark, batch_y_mark in train_loader:
                x = batch_x.float().to(self.device)
                model(
                    x,
                    batch_x_mark.float().to(self.device),
                    torch.empty(0, device=self.device),
                    batch_y_mark.float().to(self.device),
                )
                memberships.append(model._last_mu.cpu())
        reference = torch.cat(memberships).mean(dim=0)
        model.initialize_identifiable_operator(state, reference)
        scope = self.args.fuzzy_identifiable_train_scope
        antecedent_prefixes = (
            'fuzzy_centers',
            'fuzzy_log_sigma',
            'descriptor_norm.',
        )
        for name, parameter in model.named_parameters():
            if name.startswith(('Linear_', 'global_')):
                parameter.requires_grad = False
            elif scope == 'amplitude':
                parameter.requires_grad = name.startswith(
                    'identifiable_') and name.endswith(
                        ('rule_scale', 'channel_scale'))
            elif scope == 'antecedent':
                parameter.requires_grad = name.startswith(
                    antecedent_prefixes)
        print(
            'Initialized identifiable operator | reference membership: '
            '[{}] | scope: {}'.format(
                ' '.join('{:.4f}'.format(x) for x in reference.tolist()),
                scope,
            ))
        model.train()

    def _initialize_lag_alignment(self, train_loader):
        model = self.model.module if isinstance(
            self.model, nn.DataParallel) else self.model
        if self.args.model != 'FuzzyLagAlignedDLinear':
            return
        descriptors = []
        model.eval()
        with torch.no_grad():
            for batch_x, _, _, _ in train_loader:
                descriptors.append(model.raw_descriptor(
                    batch_x.float().to(self.device)).cpu())
        descriptors = torch.cat(descriptors)
        mean = descriptors.mean(dim=0)
        std = descriptors.std(dim=0).clamp_min(1e-6)
        normalized = (descriptors - mean) / std
        centers = normalized[
            torch.linspace(0, len(normalized) - 1, 5).long()].clone()
        for _ in range(30):
            labels = torch.cdist(normalized, centers).argmin(dim=1)
            updated = torch.stack([
                normalized[labels == index].mean(dim=0)
                if (labels == index).any() else centers[index]
                for index in range(5)
            ])
            if torch.allclose(updated, centers, atol=1e-5):
                break
            centers = updated
        labels = torch.cdist(normalized, centers).argmin(dim=1)
        widths = torch.stack([
            normalized[labels == index].std(dim=0).clamp_min(0.25)
            if (labels == index).sum() > 1 else torch.ones(4)
            for index in range(5)
        ])
        with torch.no_grad():
            model.descriptor_mean.copy_(mean.to(self.device))
            model.descriptor_std.copy_(std.to(self.device))
            model.fuzzy_centers.copy_(centers.to(self.device))
            model.fuzzy_log_widths.copy_(
                torch.log(torch.expm1(widths)).to(self.device))
            model.lag_stats_initialized.fill_(True)
        print('Initialized lag-alignment descriptor statistics and kmeans centers')
        model.train()

    def _initialize_fuzzy_decomposition(self, train_loader):
        model = self.model.module if isinstance(
            self.model, nn.DataParallel) else self.model
        if (
            self.args.model not in {
                'FuzzyDecompDLinear', 'PhaseAwareFuzzyDLinear',
                'HierarchicalFuzzyPhaseDecompDLinear',
            } or
            model.mode != 'fuzzy' or
            model.fuzzy_stats_initialized
        ):
            return
        cpu_rng_state = torch.get_rng_state()
        cuda_rng_state = (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        )
        descriptors = []
        model.eval()
        with torch.no_grad():
            for batch_x, _, batch_x_mark, batch_y_mark in train_loader:
                batch_x = batch_x.float().to(self.device)
                if hasattr(model, 'routing_descriptor'):
                    descriptor = model.routing_descriptor(
                        batch_x,
                        batch_x_mark.float().to(self.device),
                        batch_y_mark.float().to(self.device),
                    )
                else:
                    descriptor = model.raw_descriptor(batch_x)
                descriptors.append(descriptor.cpu())
        torch.set_rng_state(cpu_rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state_all(cuda_rng_state)
        descriptors = torch.cat(descriptors)
        mean = descriptors.mean(dim=0)
        std = descriptors.std(dim=0).clamp_min(1e-6)
        normalized = (descriptors - mean) / std
        channels = normalized.shape[1] if model.channel_wise else 1
        values = normalized.permute(1, 0, 2) if model.channel_wise else normalized[None]
        num_rules = getattr(model, 'num_rules', 3)
        centers, widths = [], []
        for channel in range(channels):
            current = values[channel]
            current_centers = current[
                torch.linspace(0, len(current) - 1, num_rules).long()].clone()
            for _ in range(30):
                labels = torch.cdist(current, current_centers).argmin(dim=1)
                current_centers = torch.stack([
                    current[labels == index].mean(dim=0)
                    if (labels == index).any() else current_centers[index]
                    for index in range(num_rules)
                ])
            labels = torch.cdist(current, current_centers).argmin(dim=1)
            centers.append(current_centers)
            widths.append(torch.stack([
                current[labels == index].std(dim=0).clamp_min(0.25)
                if (labels == index).sum() > 1 else torch.ones(model.descriptor_dim)
                for index in range(num_rules)
            ]))
        centers, widths = torch.stack(centers), torch.stack(widths)
        if not model.channel_wise:
            centers, widths = centers[0], widths[0]
        elif model.use_horizon:
            centers = centers.unsqueeze(0).repeat(model.segments, 1, 1, 1)
            widths = widths.unsqueeze(0).repeat(model.segments, 1, 1, 1)
        with torch.no_grad():
            model.descriptor_mean.copy_(mean.to(self.device))
            model.descriptor_std.copy_(std.to(self.device))
            model.fuzzy_centers.copy_(centers.to(self.device))
            model.fuzzy_log_widths.copy_(
                torch.log(torch.expm1(widths)).to(self.device))
            if getattr(model, 'use_mahalanobis', False):
                inverse_widths = widths.reciprocal().clamp_min(1e-4)
                metric = torch.diag_embed(
                    torch.log(torch.expm1(inverse_widths)).to(self.device)
                )
                model.fuzzy_metric_tril.copy_(metric)
            model.fuzzy_stats_initialized.fill_(True)
        print('Initialized fuzzy decomposition descriptor statistics and centers')
        model.train()

    def _initialize_phase_decomposition(self, train_loader):
        model = self.model.module if isinstance(
            self.model, nn.DataParallel) else self.model
        if self.args.model in {
            'StructuralUncertaintyFuzzyDLinear',
            'StructuralReliabilityFuzzyDLinear',
            'FuzzyConditionalPhaseDLinear',
            'FuzzyPhaseDynamicsDLinear',
            'HierarchicalFuzzyPhaseDecompDLinear',
        }:
            phase_models = (
                list(model.experts)
                if hasattr(model, 'experts') else [model]
            )
        else:
            phase_models = [model]
        if (
            self.args.model not in {
                'PhaseDecomposedDLinear', 'StructuralPhaseExpertDLinear',
                'StructuralUncertaintyFuzzyDLinear',
                'StructuralReliabilityFuzzyDLinear',
                'FuzzyConditionalPhaseDLinear',
                'FuzzyPhaseDynamicsDLinear',
                'HierarchicalFuzzyPhaseDecompDLinear',
            } or all(
                phase_model.phase_template_initialized
                for phase_model in phase_models
            )
        ):
            return
        reference = phase_models[0]
        sums = torch.zeros_like(reference.phase_template)
        counts = torch.zeros_like(reference.phase_template_count)
        model.eval()
        with torch.no_grad():
            for batch_x, _, batch_x_mark, _ in train_loader:
                values = batch_x.float().to(self.device)
                indices = reference.phase_index(
                    batch_x_mark.float().to(self.device))
                flat_indices = indices.reshape(-1)
                sums.index_add_(
                    0, flat_indices, values.reshape(-1, reference.channels))
                counts.index_add_(
                    0, flat_indices,
                    torch.ones_like(flat_indices, dtype=counts.dtype))
            if (counts == 0).any():
                missing = (counts == 0).nonzero().flatten().tolist()
                raise ValueError('Missing train observations for phase bins {}'.format(missing))
            for phase_model in phase_models:
                phase_model.phase_template.copy_(sums / counts[:, None])
                phase_model.phase_template_count.copy_(counts)
                phase_model.phase_template_initialized.fill_(True)
        print(
            'Initialized train-only phase template | period: {} | RMS: {:.6f}'.format(
                reference.phase_period,
                reference.phase_template.square().mean().sqrt().item()))
        model.train()

    def _initialize_structural_reliability_fuzzy(self, train_loader):
        if self.args.model != 'StructuralReliabilityFuzzyDLinear':
            return
        model = self.model.module if isinstance(
            self.model, nn.DataParallel) else self.model
        if model.fuzzy_initialized:
            return
        features = []
        model.eval()
        with torch.no_grad():
            for batch_x, _, batch_x_mark, _ in train_loader:
                current = model.structural_features(
                    batch_x.float().to(self.device),
                    batch_x_mark.float().to(self.device),
                )
                features.append(current.cpu())
        model.initialize_fuzzy(torch.cat(features).to(self.device))
        print(
            'Initialized structural reliability fuzzy rules | rules: {}'
            .format(model.rules))
        model.train()

    def _initialize_endpoint_prior(self, train_loader):
        model = self.model.module if isinstance(
            self.model, nn.DataParallel) else self.model
        if not (
            self.args.model == 'FuzzyDecompDLinear' and
            model.endpoint_reliability and
            self.args.fuzzy_decomp_init_prior_from_basic and
            not model.endpoint_prior_initialized
        ):
            return
        cpu_rng_state = torch.get_rng_state()
        cuda_rng_state = (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        )
        total = None
        count = 0
        model.eval()
        with torch.no_grad():
            for batch_x, _, _, _ in train_loader:
                membership = model.basic_membership(
                    batch_x.float().to(self.device))
                current = membership.sum(dim=0)
                total = current if total is None else total + current
                count += membership.shape[0]
            prior = (total / count).clamp_min(1e-8)
            model.global_alpha.copy_(prior.log())
            model.endpoint_prior_initialized.fill_(True)
        torch.set_rng_state(cpu_rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state_all(cuda_rng_state)
        print('Initialized endpoint prior from train mean Basic membership')
        model.train()

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        weight_decay = (
            self.args.fuzzy_weight_decay if self.args.model == 'TSKDLinear'
            else getattr(self.args, 'weight_decay', 0.0)
        )
        adam_options = {
            'betas': (
                getattr(self.args, 'adam_beta1', 0.9),
                getattr(self.args, 'adam_beta2', 0.999),
            ),
            'eps': getattr(self.args, 'adam_eps', 1e-8),
        }
        model = self.model.module if isinstance(
            self.model, nn.DataParallel) else self.model
        if (
            self.args.model == 'TSKDLinear' and
            getattr(model, 'manifold_rank', 0)
        ):
            basis = []
            regular = []
            for name, parameter in model.named_parameters():
                if not parameter.requires_grad:
                    continue
                if name.startswith((
                    'manifold_S_weight',
                    'manifold_S_bias',
                    'manifold_T_weight',
                    'manifold_T_bias',
                )):
                    basis.append(parameter)
                else:
                    regular.append(parameter)
            groups = []
            if regular:
                groups.append({
                    'params': regular,
                    'lr': self.args.learning_rate,
                    'lr_scale': 1.0,
                })
            if basis:
                groups.append({
                    'params': basis,
                    'lr': (
                        self.args.learning_rate *
                        self.args.fuzzy_manifold_basis_lr_scale
                    ),
                    'lr_scale': self.args.fuzzy_manifold_basis_lr_scale,
                })
            model_optim = optim.Adam(
                groups, weight_decay=weight_decay, **adam_options)
        else:
            parameters = [
                parameter for parameter in self.model.parameters()
                if parameter.requires_grad
            ]
            model_optim = optim.Adam(
                parameters, lr=self.args.learning_rate,
                weight_decay=weight_decay, **adam_options)
        return model_optim

    def _configure_manifold_stage(self, epoch):
        model = self.model.module if isinstance(
            self.model, nn.DataParallel) else self.model
        if not (
            self.args.model == 'TSKDLinear' and
            getattr(model, 'manifold_rank', 0) and
            (
                self.args.fuzzy_manifold_coordinate_epochs or
                self.args.fuzzy_manifold_router_epochs
            )
        ):
            return None

        coordinate_end = self.args.fuzzy_manifold_coordinate_epochs
        router_end = coordinate_end + self.args.fuzzy_manifold_router_epochs
        stage = 'coordinates' if epoch < coordinate_end else (
            'antecedent' if epoch < router_end else 'refinement')
        antecedent_prefixes = (
            'fuzzy_centers',
            'fuzzy_log_sigma',
            'descriptor_norm.',
            'latent_descriptor_norm.',
            'latent_axis',
        )
        basis_prefixes = (
            'manifold_S_weight',
            'manifold_S_bias',
            'manifold_T_weight',
            'manifold_T_bias',
        )
        for name, parameter in model.named_parameters():
            if name.startswith('Linear_'):
                continue
            is_coordinate = name == 'manifold_coordinates'
            is_basis = name.startswith(basis_prefixes)
            is_antecedent = name.startswith(antecedent_prefixes)
            if is_coordinate:
                parameter.requires_grad = stage in (
                    'coordinates', 'refinement')
            elif is_basis:
                parameter.requires_grad = stage == 'refinement'
            elif is_antecedent:
                parameter.requires_grad = stage == 'antecedent'
            else:
                parameter.requires_grad = False
        return stage

    def _select_criterion(self):
        criterion = nn.MSELoss()
        return criterion

    def _freeze_fuzzy_directions_for_amplitude(self):
        model = self.model.module if isinstance(
            self.model, nn.DataParallel) else self.model
        if not (
            self.args.model == 'TSKDLinear' and
            getattr(model, 'rule_amplitude', False)
        ):
            return False
        for name, parameter in model.named_parameters():
            if name.startswith('Linear_'):
                continue
            parameter.requires_grad = name == 'fuzzy_rule_scale'
        print('Frozen fuzzy directions; training only fuzzy_rule_scale')
        return True

    def _internal_environment_score(self, data_set):
        environments = self.args.fuzzy_stability_environments
        loader = DataLoader(
            data_set,
            batch_size=self.args.batch_size,
            shuffle=False,
            num_workers=self.args.num_workers,
            drop_last=False,
        )
        total_error = torch.zeros(environments, dtype=torch.float64)
        total_count = torch.zeros(environments, dtype=torch.float64)
        self.model.eval()
        offset = 0
        with torch.no_grad():
            for batch_x, batch_y, batch_x_mark, batch_y_mark in loader:
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                dec_inp = torch.zeros_like(
                    batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([
                    batch_y[:, :self.args.label_len, :],
                    dec_inp,
                ], dim=1).float().to(self.device)
                outputs = self.model(
                    batch_x, batch_x_mark, dec_inp, batch_y_mark)
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                target = batch_y[:, -self.args.pred_len:, f_dim:]
                sample_error = (
                    outputs - target
                ).square().mean(dim=(1, 2)).detach().cpu().double()
                for local, value in enumerate(sample_error):
                    sample_index = offset + local
                    environment = min(
                        environments - 1,
                        sample_index * environments // len(data_set),
                    )
                    total_error[environment] += value
                    total_count[environment] += 1
                offset += batch_x.shape[0]
        self.model.train()
        losses = total_error / total_count.clamp_min(1.0)
        mean = losses.mean().item()
        std = losses.std(unbiased=False).item()
        score = mean + self.args.fuzzy_direction_env_std_weight * std
        return score, mean, std, losses.tolist()

    def _fuzzy_consensus_parameters(self):
        if not (
            self.args.model == 'TSKDLinear' and
            self.args.fuzzy_env_consensus_grad
        ):
            return []
        model = self.model.module if isinstance(
            self.model, nn.DataParallel) else self.model
        parameters = []
        for name, parameter in model.named_parameters():
            if (
                parameter.requires_grad and
                name.startswith(('delta_', 'shared_delta_'))
            ):
                parameters.append(parameter)
        return parameters

    def _apply_fuzzy_environment_consensus_grad(
        self,
        batch_x,
        batch_x_mark,
        dec_inp,
        batch_y_mark,
        target,
        criterion,
        f_dim,
    ):
        parameters = self._fuzzy_consensus_parameters()
        if not parameters:
            return
        environments = min(
            self.args.fuzzy_stability_environments,
            batch_x.shape[0],
        )
        if environments < 2:
            return

        indices = torch.arange(batch_x.shape[0], device=batch_x.device)
        chunks = [
            chunk for chunk in torch.tensor_split(indices, environments)
            if chunk.numel()
        ]
        per_environment = [[] for _ in parameters]
        for chunk in chunks:
            outputs = self.model(
                batch_x[chunk],
                batch_x_mark[chunk],
                dec_inp[chunk],
                batch_y_mark[chunk],
            )
            outputs = outputs[:, -self.args.pred_len:, f_dim:]
            loss = criterion(outputs, target[chunk])
            gradients = torch.autograd.grad(
                loss,
                parameters,
                retain_graph=False,
                allow_unused=True,
            )
            for index, gradient in enumerate(gradients):
                if gradient is None:
                    gradient = torch.zeros_like(parameters[index])
                per_environment[index].append(gradient.detach())

        threshold = self.args.fuzzy_env_consensus_threshold
        for parameter, gradients in zip(parameters, per_environment):
            flat = torch.stack([
                gradient.reshape(-1) for gradient in gradients
            ], dim=0)
            mean = flat.mean(dim=0)
            mean_norm = mean.norm()
            if mean_norm <= 1e-12:
                consensus = torch.zeros_like(mean)
            else:
                cosine = (
                    flat @ mean /
                    (flat.norm(dim=1) * mean_norm).clamp_min(1e-12)
                )
                weights = (cosine - threshold).clamp_min(0.0)
                if weights.sum() <= 1e-12:
                    consensus = torch.zeros_like(mean)
                else:
                    consensus = (
                        weights[:, None] * flat
                    ).sum(dim=0) / weights.sum()
            parameter.grad = consensus.reshape_as(parameter).clone()

    def _initialize_fuzzy_centers(self, train_loader):
        model = self.model.module if isinstance(
            self.model, nn.DataParallel) else self.model
        if not (
            self.args.model == 'TSKDLinear' and
            self.args.fuzzy_quantile_init and
            model.D == 1
        ):
            return

        descriptors = []
        model.eval()
        with torch.no_grad():
            for batch_x, _, _, _ in train_loader:
                x = batch_x.float().to(self.device)
                seasonal, trend = model.decompsition(x)
                descriptors.append(
                    model._extract_regime_descriptor(
                        x, seasonal, trend).cpu())
        descriptor = torch.cat(descriptors, dim=0).squeeze(-1)
        probabilities = (
            torch.arange(model.K, dtype=descriptor.dtype) + 0.5
        ) / model.K
        centers = torch.quantile(descriptor, probabilities)
        if model.K > 1:
            spacing = (
                centers[1:] - centers[:-1]
            ).abs().mean().clamp_min(0.05)
        else:
            spacing = torch.tensor(0.5)
        log_sigma = torch.log(torch.expm1(spacing))

        with torch.no_grad():
            model.fuzzy_centers[:, 0].copy_(
                centers.to(model.fuzzy_centers.device))
            model.fuzzy_log_sigma[:, 0].fill_(
                log_sigma.item())
        print('Initialized one-dimensional fuzzy centers: [{}], sigma: {:.4f}'.format(
            ' '.join('{:.4f}'.format(value) for value in centers.tolist()),
            spacing.item()))
        model.train()

    def _load_checkpoint(self, path):
        state = torch.load(path)
        if self.args.model == 'TSKDLinear':
            self.model.load_state_dict(state, strict=False)
        else:
            self.model.load_state_dict(state)

    def _ridge_membership_basis(self, train_loader):
        model = self.model.module if isinstance(
            self.model, nn.DataParallel) else self.model
        covariance = torch.zeros(
            model.K, model.K, dtype=torch.float64)
        samples = 0
        self.model.eval()
        with torch.no_grad():
            for batch_x, _, _, _ in train_loader:
                x = batch_x.float().to(self.device)
                seasonal, trend = model.decompsition(x)
                descriptor = model._extract_regime_descriptor(
                    x, seasonal, trend)
                mu = model._compute_membership(descriptor)
                centered = mu - (1.0 / model.K)
                centered = centered.detach().cpu().double()
                covariance += centered.T @ centered
                samples += centered.shape[0]

        covariance /= max(samples, 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        order = torch.argsort(eigenvalues, descending=True)
        rank = model.K - 1
        eigenvalues = eigenvalues[order[:rank]].clamp_min(0.0)
        basis = eigenvectors[:, order[:rank]]
        for column in range(rank):
            pivot = basis[:, column].abs().argmax()
            if basis[pivot, column] < 0:
                basis[:, column].neg_()
        explained = eigenvalues / eigenvalues.sum().clamp_min(1e-12)
        return basis, explained

    def _solve_fuzzy_consequents(self, train_loader):
        model = self.model.module if isinstance(
            self.model, nn.DataParallel) else self.model
        basis, explained = self._ridge_membership_basis(train_loader)
        rank = basis.shape[1]
        feature_dim = rank * (2 * model.seq_len + 1)
        gram = torch.zeros(
            model.channels, feature_dim, feature_dim,
            dtype=torch.float64)
        rhs = torch.zeros(
            model.channels, feature_dim, model.pred_len,
            dtype=torch.float64)
        target_norm = torch.zeros(
            model.channels, dtype=torch.float64)
        samples = 0

        basis_device = basis.to(self.device, dtype=torch.float32)
        model.channel_residual_scale.fill_(1.0)
        model.residual_scale.fill_(1.0)
        self.model.eval()
        with torch.no_grad():
            for batch_x, batch_y, _, _ in train_loader:
                x = batch_x.float().to(self.device)
                target = batch_y[:, -model.pred_len:, :].float().to(
                    self.device)
                seasonal, trend = model.decompsition(x)
                base = model._apply_base_linear(seasonal, trend)
                descriptor = model._extract_regime_descriptor(
                    x, seasonal, trend)
                mu = model._compute_membership(descriptor)
                state = (mu - (1.0 / model.K)) @ basis_device

                seasonal = seasonal.permute(0, 2, 1)
                trend = trend.permute(0, 2, 1)
                seasonal_features = (
                    state[:, :, None, None] *
                    seasonal[:, None, :, :]
                ).permute(0, 2, 1, 3).reshape(
                    x.shape[0], model.channels, rank * model.seq_len)
                trend_features = (
                    state[:, :, None, None] *
                    trend[:, None, :, :]
                ).permute(0, 2, 1, 3).reshape(
                    x.shape[0], model.channels, rank * model.seq_len)
                bias_features = state[:, None, :].expand(
                    -1, model.channels, -1)
                features = torch.cat([
                    seasonal_features,
                    trend_features,
                    bias_features,
                ], dim=-1).cpu().double()
                residual = (
                    target - base
                ).permute(0, 2, 1).cpu().double()
                gram += torch.einsum(
                    'bcp,bcq->cpq', features, features)
                rhs += torch.einsum(
                    'bcp,bch->cph', features, residual)
                target_norm += residual.square().sum(dim=(0, 2))
                samples += residual.shape[0]

        def feature_penalties(active_rank, scale):
            rank_penalties = torch.tensor([
                scale * (
                    self.args.fuzzy_ridge_rank_decay ** degree
                ) if degree < active_rank else 1e12
                for degree in range(rank)
            ], dtype=torch.float64)
            feature_penalty = torch.cat([
                rank_penalties.repeat_interleave(model.seq_len),
                rank_penalties.repeat_interleave(model.seq_len),
                rank_penalties,
            ])
            return rank_penalties, feature_penalty

        ridge_scale = self.args.fuzzy_ridge_lambda
        active_rank = rank
        if self.args.fuzzy_ridge_gcv:
            candidates = [
                float(value) for value in
                self.args.fuzzy_ridge_candidates.split(',')
            ]
            ranks = sorted(set(
                max(1, min(rank, int(value)))
                for value in self.args.fuzzy_ridge_gcv_ranks.split(',')
            ))
            trials = []
            for candidate_rank in ranks:
                for candidate in candidates:
                    _, candidate_penalty = feature_penalties(
                        candidate_rank, candidate)
                    penalty_matrix = torch.diag(candidate_penalty)
                    score = 0.0
                    for channel in range(model.channels):
                        system = gram[channel] + penalty_matrix
                        cholesky = torch.linalg.cholesky(system)
                        estimate = torch.cholesky_solve(
                            rhs[channel], cholesky)
                        fitted_quadratic = (
                            estimate * (gram[channel] @ estimate)
                        ).sum()
                        rss = (
                            target_norm[channel] -
                            2.0 * (estimate * rhs[channel]).sum() +
                            fitted_quadratic
                        ).clamp_min(0.0)
                        degrees = torch.cholesky_solve(
                            gram[channel], cholesky).trace()
                        denominator = (
                            samples - degrees
                        ).clamp_min(1.0).square()
                        score += (rss / denominator).item()
                    trials.append((
                        score, candidate_rank, candidate))
            best_score = min(item[0] for item in trials)
            eligible = [
                item for item in trials
                if item[0] <= best_score * (
                    1.0 + self.args.fuzzy_ridge_gcv_tolerance)
            ]
            active_rank = min(item[1] for item in eligible)
            _, _, ridge_scale = min(
                (
                    item for item in eligible
                    if item[1] == active_rank
                ),
                key=lambda item: item[0],
            )
            print('Hybrid ridge GCV | {}'.format(' '.join(
                'r{}@{:g}: {:.6g}'.format(
                    candidate_rank, candidate, score)
                for score, candidate_rank, candidate in trials)))

        penalties, selected_feature_penalty = feature_penalties(
            active_rank, ridge_scale)
        identity = torch.diag(selected_feature_penalty)
        solutions = []
        for channel in range(model.channels):
            solutions.append(torch.linalg.solve(
                gram[channel] + identity,
                rhs[channel]))
        solution = torch.stack(solutions, dim=0)

        offset = rank * model.seq_len
        seasonal_basis = solution[:, :offset, :].reshape(
            model.channels, rank, model.seq_len, model.pred_len
        ).permute(1, 0, 3, 2)
        trend_basis = solution[:, offset:2 * offset, :].reshape(
            model.channels, rank, model.seq_len, model.pred_len
        ).permute(1, 0, 3, 2)
        bias_basis = solution[:, 2 * offset:, :].permute(1, 0, 2)

        smoothness = self.args.fuzzy_seasonal_horizon_smooth
        if smoothness > 0 and model.pred_len > 2:
            difference = torch.zeros(
                model.pred_len - 2, model.pred_len,
                dtype=torch.float64)
            positions = torch.arange(model.pred_len - 2)
            difference[positions, positions] = 1.0
            difference[positions, positions + 1] = -2.0
            difference[positions, positions + 2] = 1.0
            system = (
                torch.eye(model.pred_len, dtype=torch.float64) +
                smoothness * (difference.T @ difference)
            )
            cholesky = torch.linalg.cholesky(system)
            seasonal_matrix = seasonal_basis.permute(
                2, 0, 1, 3).reshape(model.pred_len, -1)
            bias_matrix = bias_basis.permute(
                2, 0, 1).reshape(model.pred_len, -1)
            seasonal_matrix = torch.cholesky_solve(
                seasonal_matrix, cholesky)
            bias_matrix = torch.cholesky_solve(
                bias_matrix, cholesky)
            seasonal_basis = seasonal_matrix.reshape(
                model.pred_len, rank, model.channels, model.seq_len
            ).permute(1, 2, 0, 3)
            bias_basis = bias_matrix.reshape(
                model.pred_len, rank, model.channels
            ).permute(1, 2, 0)

        basis = basis.float()
        seasonal_rules = torch.einsum(
            'kr,rchl->kchl', basis, seasonal_basis.float())
        trend_rules = torch.einsum(
            'kr,rchl->kchl', basis, trend_basis.float())
        bias_rules = torch.einsum(
            'kr,rch->kch', basis, bias_basis.float())

        shared_seasonal = seasonal_rules.mean(dim=1)
        shared_trend = trend_rules.mean(dim=1)
        shared_bias = bias_rules.mean(dim=1)
        local_seasonal = seasonal_rules - shared_seasonal[:, None, :, :]
        local_trend = trend_rules - shared_trend[:, None, :, :]
        local_bias = bias_rules - shared_bias[:, None, :]

        with torch.no_grad():
            model.shared_delta_S_weight.copy_(
                shared_seasonal.to(model.shared_delta_S_weight.device))
            model.shared_delta_T_weight.copy_(
                shared_trend.to(model.shared_delta_T_weight.device))
            model.delta_S_weight.copy_(
                local_seasonal.to(model.delta_S_weight.device))
            model.delta_T_weight.copy_(
                local_trend.to(model.delta_T_weight.device))
            model.shared_delta_S_bias.copy_(
                shared_bias.to(model.shared_delta_S_bias.device))
            model.shared_delta_T_bias.zero_()
            model.delta_S_bias.copy_(
                local_bias.to(model.delta_S_bias.device))
            model.delta_T_bias.zero_()

        component_norms = torch.sqrt(
            seasonal_basis.square().sum(dim=(1, 2, 3)) +
            trend_basis.square().sum(dim=(1, 2, 3)) +
            bias_basis.square().sum(dim=(1, 2))
        )
        print(
            'Hybrid ridge | membership variance: [{}] | rank: {} | '
            'ridge: {:g} | smooth: {:g} | penalties: [{}] | '
            'component norms: [{}]'.format(
                ' '.join('{:.4f}'.format(value)
                         for value in explained.tolist()),
                active_rank,
                ridge_scale,
                smoothness,
                ' '.join('{:.3g}'.format(value)
                         for value in penalties.tolist()),
                ' '.join('{:.3f}'.format(value)
                         for value in component_norms.tolist()),
            ))
        self.model.train()

    def _calibrate_fuzzy_residual(self, vali_loader):
        model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        if not hasattr(model, 'residual_scale'):
            return

        numerator = 0.0
        denominator = 0.0
        model.residual_scale.fill_(1.0)
        self.model.eval()
        with torch.no_grad():
            for batch_x, batch_y, batch_x_mark, batch_y_mark in vali_loader:
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :])
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1)
                self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                f_dim = -1 if self.args.features == 'MS' else 0
                base = model._last_y_base[:, -self.args.pred_len:, f_dim:]
                delta = model._last_y_delta[:, -self.args.pred_len:, f_dim:]
                true = batch_y[:, -self.args.pred_len:, f_dim:]
                numerator += (delta * (true - base)).sum().item()
                denominator += delta.square().sum().item()

        scale = numerator / max(denominator, 1e-12)
        scale = min(max(scale, 0.0), self.args.fuzzy_calibration_max_scale)
        model.residual_scale.fill_(scale)
        print('Calibrated fuzzy residual scale on validation set: {:.6f}'.format(scale))

    def _calibrate_fuzzy_channels(self, vali_loader):
        model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        if not hasattr(model, 'channel_residual_scale'):
            return

        numerator = torch.zeros(model.channels, device=self.device)
        denominator = torch.zeros(model.channels, device=self.device)
        model.channel_residual_scale.fill_(1.0)
        self.model.eval()
        with torch.no_grad():
            for batch_x, batch_y, batch_x_mark, batch_y_mark in vali_loader:
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :])
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1)
                self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                f_dim = -1 if self.args.features == 'MS' else 0
                base = model._last_y_base[:, -self.args.pred_len:, f_dim:]
                delta = model._last_y_delta[:, -self.args.pred_len:, f_dim:]
                true = batch_y[:, -self.args.pred_len:, f_dim:]
                numerator += (delta * (true - base)).sum(dim=(0, 1))
                denominator += delta.square().sum(dim=(0, 1))

        scale = numerator / denominator.clamp_min(1e-12)
        scale = scale.clamp(0.0, self.args.fuzzy_channel_calibration_max_scale)
        model.channel_residual_scale.copy_(scale)
        print('Calibrated fuzzy channel scales: [{}]'.format(
            ' '.join('{:.3f}'.format(value) for value in scale.tolist())))

    def vali(self, vali_data, vali_loader, criterion):
        total_squared_error = 0.0
        total_elements = 0
        fuzzy_base_squared_error = 0.0
        fuzzy_elements = 0
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                pred = outputs.detach()
                true = batch_y.detach()

                loss = criterion(pred, true)

                elements = true.numel()
                total_squared_error += loss.item() * elements
                total_elements += elements
                if hasattr(self.model, '_last_y_base') and self.model._last_y_base is not None:
                    yb = self.model._last_y_base[:, :, f_dim:]
                    fuzzy_base_squared_error += criterion(yb, true).item() * elements
                    fuzzy_elements += elements

        total_loss = total_squared_error / total_elements
        if fuzzy_elements:
            self._vali_fuzzy_base = fuzzy_base_squared_error / fuzzy_elements
            self._vali_fuzzy_full = total_loss
            self._vali_fuzzy_gain = self._vali_fuzzy_base - self._vali_fuzzy_full
            print("\t  fuzzy | base: {0:.4f} full: {1:.4f} gain: {2:.4f}".format(
                self._vali_fuzzy_base, self._vali_fuzzy_full, self._vali_fuzzy_gain))
        else:
            self._vali_fuzzy_base = None

        self.model.train()
        return total_loss

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        run_config = {
            'setting': setting,
            'created_at_utc': datetime.now(timezone.utc).isoformat(),
            'command': sys.argv,
            'arguments': vars(self.args),
            'environment': {
                'python': platform.python_version(),
                'platform': platform.platform(),
                'torch': torch.__version__,
                'numpy': np.__version__,
                'device': str(self.device),
                'cuda_available': torch.cuda.is_available(),
            },
        }
        config_path = os.path.join(path, 'run_config.json')
        temporary_config_path = config_path + '.tmp'
        with open(temporary_config_path, 'w', encoding='utf-8') as handle:
            json.dump(
                run_config,
                handle,
                indent=2,
                sort_keys=True,
                default=str,
            )
            handle.write('\n')
        os.replace(temporary_config_path, config_path)

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        criterion = self._select_criterion()
        self._initialize_fuzzy_centers(train_loader)
        self._initialize_identifiable_operator(train_loader)
        self._initialize_lag_alignment(train_loader)
        self._initialize_phase_decomposition(train_loader)
        self._initialize_fuzzy_decomposition(train_loader)
        self._initialize_structural_reliability_fuzzy(train_loader)
        self._initialize_endpoint_prior(train_loader)
        if self.args.model == 'TSKDLinear' and self.args.fuzzy_hybrid_ridge:
            self._solve_fuzzy_consequents(train_loader)

        if self.args.model == 'TSKDLinear' and self.args.fuzzy_preserve_base:
            initial_val_loss = self.vali(vali_data, vali_loader, criterion)
            print("Initial anchored base | Vali Loss: {:.7f}".format(initial_val_loss))
            early_stopping(initial_val_loss, self.model, path)
            if self.args.fuzzy_manifold_stage_diagnostics:
                torch.save(
                    self.model.state_dict(),
                    os.path.join(path, 'manifold_initial.pth'),
                )

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        model_optim = None
        one_cycle_scheduler = None
        manifold_stage = None
        direction_birth_path = os.path.join(path, 'direction_birth.pth')
        best_direction_score = None
        for epoch in range(self.args.train_epochs):
            current_stage = self._configure_manifold_stage(epoch)
            if model_optim is None or current_stage != manifold_stage:
                manifold_stage = current_stage
                model_optim = self._select_optimizer()
                if self.args.lradj == 'TST':
                    one_cycle_scheduler = lr_scheduler.OneCycleLR(
                        optimizer=model_optim,
                        steps_per_epoch=train_steps,
                        pct_start=self.args.pct_start,
                        epochs=self.args.train_epochs,
                        max_lr=self.args.learning_rate,
                    )
                if manifold_stage is not None:
                    trainable = sum(
                        parameter.numel()
                        for parameter in self.model.parameters()
                        if parameter.requires_grad
                    )
                    print(
                        'Manifold stage: {} | trainable parameters: {}'.format(
                            manifold_stage, trainable))
            iter_count = 0
            train_loss = []
            role_rank_losses = []
            fuzzy_entropies = [] if hasattr(self.model, '_last_y_base') else None
            fuzzy_rules = [] if hasattr(self.model, '_last_y_base') else None

            self.model.train()
            if self.args.model == 'StructuralReliabilityFuzzyDLinear':
                model = self.model.module if isinstance(
                    self.model, nn.DataParallel) else self.model
                model.set_training_epoch(epoch)
            if (
                self.args.model == 'TSKDLinear' and
                self.args.fuzzy_calibrate_channels and
                not self.args.fuzzy_hybrid_ridge
            ):
                model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
                model.channel_residual_scale.fill_(1.0)
            epoch_time = time.time()
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(
                            batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    outputs = self.model(
                        batch_x, batch_x_mark, dec_inp, batch_y_mark)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:]
                prediction_loss = criterion(outputs, batch_y)
                loss = prediction_loss
                train_loss.append(prediction_loss.item())

                model_for_aux = self.model.module if isinstance(
                    self.model, nn.DataParallel) else self.model
                if (
                    self.args.fuzzy_aux_loss_weight > 0 and
                    hasattr(model_for_aux, 'auxiliary_loss')
                ):
                    loss = loss + (
                        self.args.fuzzy_aux_loss_weight *
                        model_for_aux.auxiliary_loss()
                    )

                if (
                    self.args.model == 'FuzzyDecompDLinear' and
                    self.args.fuzzy_decomp_competence_weight > 0
                ):
                    model = self.model.module if isinstance(
                        self.model, nn.DataParallel) else self.model
                    loss = loss + (
                        self.args.fuzzy_decomp_competence_weight *
                        model.competence_loss(batch_x, batch_y)
                    )

                if (
                    self.args.model == 'FuzzyDecompDLinear' and
                    self.args.fuzzy_decomp_reliability_weight > 0
                ):
                    model = self.model.module if isinstance(
                        self.model, nn.DataParallel) else self.model
                    loss = loss + (
                        self.args.fuzzy_decomp_reliability_weight *
                        model.reliability_loss()
                    )

                if (
                    self.args.model == 'FuzzyDecompDLinear' and
                    self.args.fuzzy_decomp_basis_gate_weight > 0
                ):
                    model = self.model.module if isinstance(
                        self.model, nn.DataParallel) else self.model
                    loss = loss + (
                        self.args.fuzzy_decomp_basis_gate_weight *
                        model.basis_gate_loss()
                    )

                if self.args.model in {
                    'FuzzyNestedBandDLinear',
                    'FuzzyBandConsequentDLinear',
                    'LevelShapeFuzzyBandConsequentDLinear',
                    'FuzzyRoleDecompositionDLinear',
                    'RoleStableFuzzyDecompositionDLinear',
                    'LevelShapeMLPBandConsequentDLinear',
                    'ChannelPeriodicAnchorFuzzyBandConsequentDLinear',
                    'LowRankChannelConsequentFuzzyBandDLinear',
                    'GatedLowRankChannelConsequentFuzzyBandDLinear',
                    'ClusteredGatedLowRankChannelConsequentFuzzyBandDLinear',
                    'PropagationFuzzyBandConsequentDLinear',
                    'UnifiedFuzzyBandConsequentDLinear',
                    'MechanismInputFuzzyLevelShapeDLinear',
                    'BandSourceFuzzyLevelShapeDLinear',
                    'RelativeMultiRoleFuzzyDLinear',
                    'FuzzyDynamicOperatorLevelShapeDLinear',
                    'NullPriorFuzzyDynamicOperatorLevelShapeDLinear',
                    'RiskAwareFuzzyDynamicOperatorLevelShapeDLinear',
                    'PseudoFutureRobustFuzzyDynamicOperatorLevelShapeDLinear',
                    'OperatorSupervisedFuzzyDynamicOperatorLevelShapeDLinear',
                    'FuzzyPropagationKernelBankDLinear',
                    'ScaleNormalizedFuzzyPropagationKernelBankDLinear',
                    'MultiPropagationOutputFuzzyDLinear',
                    'SignedFallbackFuzzyPropagationKernelBankDLinear',
                    'SignedEvidenceFallbackFuzzyPropagationKernelBankDLinear',
                    'AdaptiveRuleFuzzyPropagationKernelBankDLinear',
                }:
                    model = self.model.module if isinstance(
                        self.model, nn.DataParallel) else self.model
                    loss = loss + (
                        self.args.nested_band_mono_weight *
                        model.auxiliary_loss()
                    )

                if (
                    self.args.model == 'FuzzyRoleDecompositionDLinear' and
                    self.args.role_rank_weight > 0
                ):
                    model = self.model.module if isinstance(
                        self.model, nn.DataParallel) else self.model
                    role_rank_loss = model.counterfactual_rank_loss(
                        batch_y,
                        margin=self.args.role_rank_margin,
                        temperature=self.args.role_rank_temperature,
                        shuffle_target=self.args.role_rank_shuffle_target,
                    )
                    role_rank_losses.append(role_rank_loss.item())
                    loss = loss + (
                        self.args.role_rank_weight * role_rank_loss
                    )

                if self.args.model == 'StructuralUncertaintyFuzzyDLinear':
                    model = self.model.module if isinstance(
                        self.model, nn.DataParallel) else self.model
                    loss = loss + (
                        self.args.u3_nll_weight *
                        model.uncertainty_nll(batch_y)
                    )

                if (
                    self.args.model == 'OperatorSupervisedFuzzyDynamicOperatorLevelShapeDLinear'
                    and self.args.fuzzy_operator_mechanism_weight > 0
                ):
                    model = self.model.module if isinstance(
                        self.model, nn.DataParallel) else self.model
                    loss = loss + (
                        self.args.fuzzy_operator_mechanism_weight *
                        model.mechanism_loss(batch_y)
                    )

                if (
                    self.args.model == 'RelativeRegretFuzzyDLinear' and
                    self.args.u4_regret_mode == 'regret_fuzzy'
                ):
                    model = self.model.module if isinstance(
                        self.model, nn.DataParallel) else self.model
                    loss = loss + (
                        self.args.u4_regret_weight *
                        model.relative_regret_loss(batch_y)
                    )

                if self.args.model == 'StructuralReliabilityFuzzyDLinear':
                    model = self.model.module if isinstance(
                        self.model, nn.DataParallel) else self.model
                    loss = loss + (
                        self.args.srf_reliability_weight *
                        model.router_loss(batch_y)
                    ) + (
                        self.args.srf_expert_weight *
                        model.expert_loss(batch_y)
                    )

                if self.args.model == 'TSKDLinear':
                    model = self.model.module if isinstance(
                        self.model, nn.DataParallel) else self.model
                    auxiliary = model.fuzzy_auxiliary_loss(batch_y)
                    loss = loss + (
                        self.args.fuzzy_uniform_weight *
                        auxiliary.get('uniform', loss.new_zeros(()))
                    ) + (
                        self.args.fuzzy_separation_weight *
                        auxiliary.get('separation', loss.new_zeros(()))
                    ) + (
                        self.args.fuzzy_sharpness_weight *
                        auxiliary.get('sharpness', loss.new_zeros(()))
                    ) + (
                        self.args.fuzzy_specialist_weight *
                        auxiliary.get('specialist', loss.new_zeros(()))
                    ) + (
                        self.args.fuzzy_stability_weight *
                        auxiliary.get('stability', loss.new_zeros(()))
                    ) + (
                        self.args.fuzzy_worst_gain_weight *
                        auxiliary.get('worst_gain', loss.new_zeros(()))
                    ) + (
                        self.args.fuzzy_manifold_orthogonal_weight *
                        auxiliary.get(
                            'manifold_orthogonal',
                            loss.new_zeros(()),
                        )
                    ) + (
                        self.args.fuzzy_scale_competence_weight *
                        auxiliary.get(
                            'scale_competence',
                            loss.new_zeros(()),
                        )
                    ) + (
                        self.args.fuzzy_identifiable_amplitude_weight *
                        auxiliary.get(
                            'identifiable_amplitude',
                            loss.new_zeros(()),
                        )
                    ) + (
                        self.args.fuzzy_identifiable_channel_weight *
                        auxiliary.get(
                            'identifiable_channel',
                            loss.new_zeros(()),
                        )
                    ) + (
                        self.args.fuzzy_channel_stress_weight *
                        auxiliary.get(
                            'channel_stress',
                            loss.new_zeros(()),
                        )
                    )

                if fuzzy_entropies is not None and self.model._last_entropy is not None:
                    fuzzy_entropies.append(self.model._last_entropy.item())
                    fuzzy_rules.append(self.model._last_rule_usage.cpu())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    if hasattr(self.model, '_last_y_base'):
                        yb = self.model._last_y_base[:, :, f_dim:]
                        base_mse = criterion(yb, batch_y).item()
                        full_mse = prediction_loss.item()
                        if hasattr(self.model, 'tangent_coeff'):
                            dS = self.model.tangent_coeff.norm().item()
                            dT = 0.0
                        elif hasattr(self.model, 'structured_S_coeff'):
                            dS = self.model.structured_S_coeff.norm().item()
                            dT = self.model.structured_T_coeff.norm().item()
                        elif hasattr(self.model, 'delta_S_basis'):
                            dS = self.model.delta_S_basis.norm().item()
                            dT = self.model.delta_T_basis.norm().item()
                        elif hasattr(self.model, 'operator_S_weight'):
                            base_s = torch.stack([
                                layer.weight
                                for layer in self.model.Linear_Seasonal
                            ], dim=0)
                            base_t = torch.stack([
                                layer.weight
                                for layer in self.model.Linear_Trend
                            ], dim=0)
                            dS = (
                                self.model.operator_S_weight -
                                base_s[None]
                            ).norm().item()
                            dT = (
                                self.model.operator_T_weight -
                                base_t[None]
                            ).norm().item()
                        elif hasattr(self.model, 'operator_S_coeff'):
                            dS = self.model.operator_S_coeff.norm().item()
                            dT = self.model.operator_T_coeff.norm().item()
                        elif hasattr(self.model, 'manifold_coordinates'):
                            dS = self.model.manifold_coordinates.norm().item()
                            dT = self.model._manifold_orthogonality_loss().item()
                        else:
                            dS = self.model.delta_S_weight.norm().item()
                            dT = self.model.delta_T_weight.norm().item()
                        ent = self.model._last_entropy.item()
                        ru = ' '.join(f'{x:.2f}' for x in self.model._last_rule_usage.tolist())
                        print("\t  fuzzy | base_mse: {0:.4f} full_mse: {1:.4f} gain: {2:.4f} | ||dS||: {3:.6f} ||dT||: {4:.6f} | H: {5:.3f} | ru: [{6}]".format(
                            base_mse, full_mse, base_mse - full_mse, dS, dT, ent, ru))
                        if self.model._last_auxiliary:
                            auxiliary_log = self.model._last_auxiliary
                            print("\t  fuzzy aux | uniform: {0:.4f} separation: {1:.4f} sharpness: {2:.4f}".format(
                                auxiliary_log['uniform'].item(),
                                auxiliary_log['separation'].item(),
                                auxiliary_log['sharpness'].item()))
                            if 'specialist' in auxiliary_log:
                                print("\t  fuzzy specialist | loss: {:.4f}".format(
                                    auxiliary_log['specialist'].item()))
                            if 'scale_competence' in auxiliary_log:
                                print(
                                    "\t  fuzzy scale competence | loss: "
                                    "{:.4f} confidence: {:.4f}".format(
                                        auxiliary_log[
                                            'scale_competence'].item(),
                                        auxiliary_log[
                                            'scale_competence_confidence'
                                        ].item(),
                                    ))
                        if hasattr(self.model, '_last_scale_weights'):
                            scale_weights = self.model._last_scale_weights
                            reduce_dims = tuple(
                                range(scale_weights.ndim - 1))
                            scale_usage = scale_weights.mean(
                                dim=reduce_dims).cpu().tolist()
                            print("\t  fuzzy scales | strength: {0:.4f} usage: [{1}]".format(
                                self.model.decomposition_strength.item(),
                                ' '.join('{:.3f}'.format(value) for value in scale_usage)))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    self._apply_fuzzy_environment_consensus_grad(
                        batch_x,
                        batch_x_mark,
                        dec_inp,
                        batch_y_mark,
                        batch_y,
                        criterion,
                        f_dim,
                    )
                    model_optim.step()
                if one_cycle_scheduler is not None:
                    one_cycle_scheduler.step()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            if (
                self.args.model == 'TSKDLinear' and
                self.args.fuzzy_hybrid_ridge and
                (epoch + 1) % self.args.fuzzy_ridge_interval == 0
            ):
                self._solve_fuzzy_consequents(train_loader)
            elif self.args.model == 'TSKDLinear' and self.args.fuzzy_calibrate_channels:
                self._calibrate_fuzzy_channels(train_loader)
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss = float('nan') if self.args.disable_epoch_test else \
                self.vali(test_data, test_loader, criterion)

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss))
            if role_rank_losses:
                model = self.model.module if isinstance(
                    self.model, nn.DataParallel) else self.model
                stats = model._last_role_rank_stats or {}
                print(
                    "\t  role rank | mean loss: {:.6f} active cells: {} "
                    "pairs: {} clear fraction: {:.3f} shuffled: {}".format(
                        float(np.mean(role_rank_losses)),
                        stats.get('active_cells', 0),
                        stats.get('pairs', 0),
                        stats.get('clear_fraction', float('nan')),
                        stats.get('shuffled', False),
                    )
                )
            if (
                self.args.model == 'TSKDLinear' and
                self.args.fuzzy_direction_birth_epochs and
                epoch < self.args.fuzzy_direction_birth_epochs
            ):
                score, env_mean, env_std, env_losses = (
                    self._internal_environment_score(train_data))
                print(
                    "\t  direction birth | score: {0:.7f} "
                    "mean: {1:.7f} std: {2:.7f} env: [{3}]".format(
                        score,
                        env_mean,
                        env_std,
                        ' '.join(
                            '{:.5f}'.format(value)
                            for value in env_losses),
                    ))
                if best_direction_score is None or score < best_direction_score:
                    best_direction_score = score
                    torch.save(self.model.state_dict(), direction_birth_path)
                    print(
                        "\t  direction birth | saved internal-best direction")
            if (
                self.args.model == 'TSKDLinear' and
                self.args.fuzzy_direction_birth_epochs and
                epoch + 1 == self.args.fuzzy_direction_birth_epochs and
                os.path.exists(direction_birth_path)
            ):
                self._load_checkpoint(direction_birth_path)
                if self._freeze_fuzzy_directions_for_amplitude():
                    model_optim = self._select_optimizer()
                    early_stopping = EarlyStopping(
                        patience=self.args.patience,
                        verbose=True,
                    )
            if fuzzy_entropies is not None and len(fuzzy_entropies) > 0:
                avg_H = np.mean(fuzzy_entropies)
                avg_ru = np.mean(fuzzy_rules, axis=0)
                ru_str = ' '.join(f'{x:.3f}' for x in avg_ru)
                print("\t  fuzzy epoch | avg H: {0:.4f} | avg rule_usage: [{1}]".format(avg_H, ru_str))
            early_stopping(vali_loss, self.model, path)
            if (
                self.args.model == 'TSKDLinear' and
                self.args.fuzzy_manifold_stage_diagnostics and
                epoch + 1 in {
                    self.args.fuzzy_manifold_coordinate_epochs,
                    (
                        self.args.fuzzy_manifold_coordinate_epochs +
                        self.args.fuzzy_manifold_router_epochs
                    ),
                    self.args.train_epochs,
                }
            ):
                torch.save(
                    self.model.state_dict(),
                    os.path.join(
                        path, 'manifold_epoch_{}.pth'.format(epoch + 1)),
                )
            if early_stopping.early_stop:
                print("Early stopping")
                break

            if one_cycle_scheduler is None:
                adjust_learning_rate(model_optim, epoch + 1, self.args)
            else:
                print('Updating base learning rate to {}'.format(
                    one_cycle_scheduler.get_last_lr()[0]))

        if (
            self.args.model == 'TSKDLinear' and
            self.args.fuzzy_manifold_stage_diagnostics
        ):
            diagnostic_paths = [
                os.path.join(path, name)
                for name in [
                    'manifold_initial.pth',
                    'manifold_epoch_{}.pth'.format(
                        self.args.fuzzy_manifold_coordinate_epochs),
                    'manifold_epoch_{}.pth'.format(
                        self.args.fuzzy_manifold_coordinate_epochs +
                        self.args.fuzzy_manifold_router_epochs),
                    'manifold_epoch_{}.pth'.format(self.args.train_epochs),
                ]
                if os.path.exists(os.path.join(path, name))
            ]
            for diagnostic_path in diagnostic_paths:
                self._load_checkpoint(diagnostic_path)
                diagnostic_loss = self.vali(
                    test_data, test_loader, criterion)
                print(
                    'Manifold TEST diagnostic | {}: {:.7f}'.format(
                        os.path.basename(diagnostic_path),
                        diagnostic_loss,
                    ))

        best_model_path = path + '/' + 'checkpoint.pth'
        if self.args.fuzzy_save_last:
            torch.save(self.model.state_dict(), best_model_path)
            print('Saved final epoch checkpoint for inner-train protocol')
        self._load_checkpoint(best_model_path)
        if self.args.model == 'TSKDLinear' and self.args.fuzzy_calibrate_residual:
            self._calibrate_fuzzy_residual(vali_loader)
            torch.save(self.model.state_dict(), best_model_path)

        return self.model

    @staticmethod
    def _test_corruption_spec(corruption, level):
        if corruption == 'none':
            return {}
        if level not in (1, 2, 3):
            raise ValueError(
                'test_corruption_level must be 1, 2, or 3 when '
                'test_corruption is enabled')
        if corruption == 'gaussian':
            return {'noise_std': (0.05, 0.10, 0.20)[level - 1]}
        if corruption == 'missing':
            return {'missing_rate': (0.05, 0.10, 0.20)[level - 1]}
        if corruption == 'spike':
            return {
                'spike_rate': (0.01, 0.03, 0.05)[level - 1],
                'spike_amplitude': (1.0, 2.0, 3.0)[level - 1],
            }
        raise ValueError('Unsupported test corruption: {}'.format(corruption))

    @classmethod
    def _apply_test_corruption(
        cls, batch_x, corruption, level, generator
    ):
        spec = cls._test_corruption_spec(corruption, level)
        if corruption == 'none':
            return batch_x
        if corruption == 'gaussian':
            noise = torch.randn(
                batch_x.shape,
                device=batch_x.device,
                dtype=batch_x.dtype,
                generator=generator,
            )
            return batch_x + spec['noise_std'] * noise
        if corruption == 'missing':
            mask = torch.rand(
                batch_x.shape,
                device=batch_x.device,
                generator=generator,
            ) < spec['missing_rate']
            # Inputs are standardized with train statistics, so zero is the
            # train-mean fill value and uses no future information.
            return batch_x.masked_fill(mask, 0.0)
        mask = torch.rand(
            batch_x.shape,
            device=batch_x.device,
            generator=generator,
        ) < spec['spike_rate']
        signs = torch.where(
            torch.rand(
                batch_x.shape,
                device=batch_x.device,
                generator=generator,
            ) < 0.5,
            -torch.ones_like(batch_x),
            torch.ones_like(batch_x),
        )
        return batch_x + (
            mask.to(batch_x.dtype) * signs * spec['spike_amplitude']
        )

    def _last_test_allocation(self):
        model = self.model.module if isinstance(
            self.model, nn.DataParallel) else self.model
        allocation = getattr(model, '_last_allocation', None)
        return (
            allocation.detach().clone()
            if allocation is not None else None
        )

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')
        if test:
            print('loading model')
            self._load_checkpoint(os.path.join('./checkpoints/' + setting, 'checkpoint.pth'))

        preds = []
        trues = []
        corruption = getattr(self.args, 'test_corruption', 'none')
        corruption_level = getattr(
            self.args, 'test_corruption_level', 0)
        corruption_seed = getattr(
            self.args, 'test_corruption_seed', 3407)
        corruption_enabled = corruption != 'none'
        corruption_generator = None
        membership_shift_sum = 0.0
        membership_shift_count = 0
        if corruption_enabled:
            corruption_spec = self._test_corruption_spec(
                corruption, corruption_level)
            corruption_generator = torch.Generator(device=self.device)
            corruption_generator.manual_seed(corruption_seed)
            print(
                'robustness setup | corruption:{} level:{} seed:{} '
                'spec:{}'.format(
                    corruption, corruption_level, corruption_seed,
                    corruption_spec,
                ))
        robustness_suffix = (
            '_{}_l{}_seed{}'.format(
                corruption, corruption_level, corruption_seed)
            if corruption_enabled else ''
        )
        test_result_root = (
            './test_results_robustness/'
            if corruption_enabled else './test_results/'
        )
        folder_path = test_result_root + setting + robustness_suffix + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                clean_allocation = None
                if corruption_enabled:
                    if self.args.use_amp:
                        with torch.cuda.amp.autocast():
                            self.model(
                                batch_x, batch_x_mark, dec_inp, batch_y_mark)
                    else:
                        self.model(
                            batch_x, batch_x_mark, dec_inp, batch_y_mark)
                    clean_allocation = self._last_test_allocation()
                    batch_x = self._apply_test_corruption(
                        batch_x,
                        corruption,
                        corruption_level,
                        corruption_generator,
                    )
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                if corruption_enabled and clean_allocation is not None:
                    corrupted_allocation = self._last_test_allocation()
                    if corrupted_allocation is not None:
                        membership_shift_sum += (
                            clean_allocation - corrupted_allocation
                        ).abs().sum().item()
                        membership_shift_count += clean_allocation.numel()

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, :]
                batch_y = batch_y[:, -self.args.pred_len:, :].to(self.device)
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()
                if test_data.scale and self.args.inverse:
                    shape = batch_y.shape
                    if outputs.shape[-1] != batch_y.shape[-1]:
                        outputs = np.tile(outputs, [1, 1, int(batch_y.shape[-1] / outputs.shape[-1])])
                    outputs = test_data.inverse_transform(outputs.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    batch_y = test_data.inverse_transform(batch_y.reshape(shape[0] * shape[1], -1)).reshape(shape)

                outputs = outputs[:, :, f_dim:]
                batch_y = batch_y[:, :, f_dim:]

                pred = outputs
                true = batch_y

                preds.append(pred)
                trues.append(true)
                if not corruption_enabled and i % 20 == 0:
                    input = batch_x.detach().cpu().numpy()
                    if test_data.scale and self.args.inverse:
                        shape = input.shape
                        input = test_data.inverse_transform(input.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    gt = np.concatenate((input[0, :, -1], true[0, :, -1]), axis=0)
                    pd = np.concatenate((input[0, :, -1], pred[0, :, -1]), axis=0)
                    visual(gt, pd, os.path.join(folder_path, str(i) + '.pdf'))

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        print('test shape:', preds.shape, trues.shape)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        print('test shape:', preds.shape, trues.shape)

        # result save
        result_root = (
            './results_robustness/' if corruption_enabled else './results/')
        folder_path = result_root + setting + robustness_suffix + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        # dtw calculation
        if self.args.use_dtw:
            dtw_list = []
            manhattan_distance = lambda x, y: np.abs(x - y)
            for i in range(preds.shape[0]):
                x = preds[i].reshape(-1, 1)
                y = trues[i].reshape(-1, 1)
                if i % 100 == 0:
                    print("calculating dtw iter:", i)
                d, _, _, _ = accelerated_dtw(x, y, dist=manhattan_distance)
                dtw_list.append(d)
            dtw = np.array(dtw_list).mean()
        else:
            dtw = 'Not calculated'

        mae, mse, rmse, mape, mspe = metric(preds, trues)
        print('mse:{}, mae:{}, dtw:{}'.format(mse, mae, dtw))
        if corruption_enabled:
            membership_abs_shift = (
                membership_shift_sum / membership_shift_count
                if membership_shift_count else float('nan')
            )
            print(
                'robustness | corruption:{} level:{} seed:{} '
                'membership_abs_shift:{:.9f}'.format(
                    corruption,
                    corruption_level,
                    corruption_seed,
                    membership_abs_shift,
                ))
        result_log = (
            "result_robustness_long_term_forecast.txt"
            if corruption_enabled else "result_long_term_forecast.txt"
        )
        f = open(result_log, 'a')
        f.write(setting + robustness_suffix + "  \n")
        f.write('mse:{}, mae:{}, dtw:{}'.format(mse, mae, dtw))
        f.write('\n')
        f.write('\n')
        f.close()

        np.save(folder_path + 'metrics.npy', np.array([mae, mse, rmse, mape, mspe]))
        if not getattr(self.args, 'disable_test_array_save', False):
            np.save(folder_path + 'pred.npy', preds)
            np.save(folder_path + 'true.npy', trues)

        return
