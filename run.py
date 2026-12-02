import argparse
import os
import torch
import torch.backends
from utils.print_args import print_args
import random
import numpy as np

if __name__ == '__main__':
    fix_seed = 2021
    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    np.random.seed(fix_seed)

    parser = argparse.ArgumentParser(description='TimesNet')

    # basic config
    parser.add_argument('--task_name', type=str, required=True, default='long_term_forecast',
                        help='task name, options:[long_term_forecast, short_term_forecast, imputation, classification, anomaly_detection]')
    parser.add_argument('--is_training', type=int, required=True, default=1, help='status')
    parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
    parser.add_argument('--model', type=str, required=True, default='Autoformer',
                        help='model name, options: [Autoformer, Transformer, TimesNet]')
    parser.add_argument('--protocol_id', type=str, default='',
                        help='frozen experiment protocol identifier')
    parser.add_argument('--candidate_id', type=str, default='',
                        help='frozen hyperparameter-candidate identifier')
    parser.add_argument('--run_role', type=str, default='unspecified',
                        choices=['unspecified', 'smoke', 'tuning', 'confirmatory', 'ablation'],
                        help='role of this run in the revision experiment plan')

    # data loader
    parser.add_argument('--data', type=str, required=True, default='ETTh1', help='dataset type')
    parser.add_argument('--root_path', type=str, default='./data/ETT/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
    parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')

    # forecasting task
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='start token length')
    parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
    parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')
    parser.add_argument('--inverse', action='store_true', help='inverse output data', default=False)

    # inputation task
    parser.add_argument('--mask_rate', type=float, default=0.25, help='mask ratio')

    # anomaly detection task
    parser.add_argument('--anomaly_ratio', type=float, default=0.25, help='prior anomaly ratio (%%)')

    # model define
    parser.add_argument('--expand', type=int, default=2, help='expansion factor for Mamba')
    parser.add_argument('--d_conv', type=int, default=4, help='conv kernel size for Mamba')
    parser.add_argument('--tv_dt', type=int, default=0, help='whether to use time variant dt for MambaSL')
    parser.add_argument('--tv_B', type=int, default=0, help='whether to use time variant B for MambaSL')
    parser.add_argument('--tv_C', type=int, default=0, help='whether to use time variant C for MambaSL')
    parser.add_argument('--use_D', type=int, default=0, help='whether to use D for MambaSL')
    parser.add_argument('--top_k', type=int, default=5, help='for TimesBlock')
    parser.add_argument('--num_kernels', type=int, default=6, help='for Inception')
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=7, help='output size')
    parser.add_argument('--d_model', type=int, default=512, help='dimension of model')
    parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
    parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=2048, help='dimension of fcn')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--distil', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True)
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--channel_independence', type=int, default=1,
                        help='0: channel dependence 1: channel independence for FreTS model')
    parser.add_argument('--decomp_method', type=str, default='moving_avg',
                        help='method of series decompsition, only support moving_avg or dft_decomp')
    parser.add_argument('--use_norm', type=int, default=1, help='whether to use normalize; True 1 False 0')
    parser.add_argument('--use_revin', action='store_true', default=False,
                        help='apply reversible instance normalization around the forecasting model')
    parser.add_argument('--down_sampling_layers', type=int, default=0, help='num of down sampling layers')
    parser.add_argument('--down_sampling_window', type=int, default=1, help='down sampling window size')
    parser.add_argument('--down_sampling_method', type=str, default=None,
                        help='down sampling method, only support avg, max, conv')
    parser.add_argument('--seg_len', type=int, default=96,
                        help='the length of segmen-wise iteration of SegRNN')
    parser.add_argument('--external_mole_root', type=str, default='',
                        help='path to the pinned external MoLE repository checkout')
    parser.add_argument('--external_freqmoe_root', type=str, default='',
                        help='path to the pinned external FreqMoE repository checkout')
    parser.add_argument('--t_dim', type=int, default=1,
                        help='number of MoLE prediction heads')
    parser.add_argument('--head_dropout', type=float, default=0.0,
                        help='MoLE head-dropout probability')
    parser.add_argument('--freq_num_blocks', type=int, default=3,
                        help='number of FreqMoE prediction blocks')
    parser.add_argument('--expert_num', type=int, default=3,
                        help='number of FreqMoE frequency experts')
    parser.add_argument('--dropout_freq', type=float, default=0.3,
                        help='FreqMoE complex-frequency dropout probability')

    # optimization
    parser.add_argument('--num_workers', type=int, default=10, help='data loader num workers')
    parser.add_argument('--itr', type=int, default=1, help='experiments times')
    parser.add_argument('--train_epochs', type=int, default=10, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')
    parser.add_argument('--patience', type=int, default=3, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.0,
                        help='Adam weight decay for non-TSKDLinear models')
    parser.add_argument('--adam_beta1', type=float, default=0.9,
                        help='Adam first-moment coefficient')
    parser.add_argument('--adam_beta2', type=float, default=0.999,
                        help='Adam second-moment coefficient')
    parser.add_argument('--adam_eps', type=float, default=1e-8,
                        help='Adam numerical-stability constant')
    parser.add_argument('--des', type=str, default='test', help='exp description')
    parser.add_argument('--loss', type=str, default='MSE', help='loss function')
    parser.add_argument('--lradj', type=str, default='type1', help='adjust learning rate')
    parser.add_argument('--pct_start', type=float, default=0.2,
                        help='fraction of OneCycleLR steps used for warm-up when lradj=TST')
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)
    parser.add_argument('--disable_epoch_test', action='store_true', default=False,
                        help='do not evaluate the test split during training epochs')
    parser.add_argument('--legacy_eval_shuffle', action='store_true', default=False,
                        help='shuffle validation batches to reproduce the legacy training RNG stream')
    parser.add_argument(
        '--isolate_loader_rng', action='store_true', default=False,
        help=(
            'use independent deterministic RNG streams for train, validation, '
            'and test data loaders so evaluation cannot change later training '
            'batch permutations'
        ),
    )
    parser.add_argument('--skip_final_test', action='store_true', default=False,
                        help='train and validate without running the final test evaluation')
    parser.add_argument('--disable_test_array_save', action='store_true', default=False,
                        help='save test metrics but skip full pred.npy and true.npy arrays')
    parser.add_argument(
        '--test_corruption', type=str, default='none',
        choices=['none', 'gaussian', 'missing', 'spike'],
        help='optional input corruption used only during test-time robustness evaluation')
    parser.add_argument(
        '--test_corruption_level', type=int, default=0,
        choices=[0, 1, 2, 3],
        help='test corruption severity; 0 is reserved for an uncorrupted test')
    parser.add_argument(
        '--test_corruption_seed', type=int, default=3407,
        help='random seed for deterministic test-time corruption')

    # GPU
    parser.add_argument('--use_gpu', action='store_true', default=True, help='use gpu (default: on)')
    parser.add_argument('--no_use_gpu', action='store_false', dest='use_gpu', help='disable gpu (force cpu)')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--gpu_type', type=str, default='cuda', help='gpu type')  # cuda or mps
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')

    # de-stationary projector params
    parser.add_argument('--p_hidden_dims', type=int, nargs='+', default=[128, 128],
                        help='hidden layer dimensions of projector (List)')
    parser.add_argument('--p_hidden_layers', type=int, default=2, help='number of hidden layers in projector')

    # metrics (dtw)
    parser.add_argument('--use_dtw', action='store_true', default=False,
                        help='enable dtw metric (time consuming; default: off)')

    # Augmentation
    parser.add_argument('--augmentation_ratio', type=int, default=0, help="How many times to augment")
    parser.add_argument('--seed', type=int, default=2, help="Randomization seed")
    parser.add_argument('--experiment_seed', type=int, default=-1,
                        help='training seed override; negative preserves the legacy fixed seed 2021')
    parser.add_argument('--jitter', default=False, action="store_true", help="Jitter preset augmentation")
    parser.add_argument('--scaling', default=False, action="store_true", help="Scaling preset augmentation")
    parser.add_argument('--permutation', default=False, action="store_true",
                        help="Equal Length Permutation preset augmentation")
    parser.add_argument('--randompermutation', default=False, action="store_true",
                        help="Random Length Permutation preset augmentation")
    parser.add_argument('--magwarp', default=False, action="store_true", help="Magnitude warp preset augmentation")
    parser.add_argument('--timewarp', default=False, action="store_true", help="Time warp preset augmentation")
    parser.add_argument('--windowslice', default=False, action="store_true", help="Window slice preset augmentation")
    parser.add_argument('--windowwarp', default=False, action="store_true", help="Window warp preset augmentation")
    parser.add_argument('--rotation', default=False, action="store_true", help="Rotation preset augmentation")
    parser.add_argument('--spawner', default=False, action="store_true", help="SPAWNER preset augmentation")
    parser.add_argument('--dtwwarp', default=False, action="store_true", help="DTW warp preset augmentation")
    parser.add_argument('--shapedtwwarp', default=False, action="store_true", help="Shape DTW warp preset augmentation")
    parser.add_argument('--wdba', default=False, action="store_true", help="Weighted DBA preset augmentation")
    parser.add_argument('--discdtw', default=False, action="store_true",
                        help="Discrimitive DTW warp preset augmentation")
    parser.add_argument('--discsdtw', default=False, action="store_true",
                        help="Discrimitive shapeDTW warp preset augmentation")
    parser.add_argument('--extra_tag', type=str, default="", help="Anything extra")

    # TimeXer
    parser.add_argument('--patch_len', type=int, default=16, help='patch length')

    # GCN
    parser.add_argument('--node_dim', type=int, default=10, help='each node embbed to dim dimentions')
    parser.add_argument('--gcn_depth', type=int, default=2, help='')
    parser.add_argument('--gcn_dropout', type=float, default=0.3, help='')
    parser.add_argument('--propalpha', type=float, default=0.3, help='')
    parser.add_argument('--conv_channel', type=int, default=32, help='')
    parser.add_argument('--skip_channel', type=int, default=32, help='')

    parser.add_argument('--individual', action='store_true', default=False,
                        help='DLinear: a linear layer for each variate(channel) individually')
    parser.add_argument('--lag_align_mode', type=str, default='none',
                        choices=['none', 'fixed', 'global', 'fuzzy'])
    parser.add_argument('--lag_align_fixed_r', type=int, default=0)
    parser.add_argument('--lag_align_temperature', type=float, default=1.0)
    parser.add_argument('--fuzzy_decomp_mode', type=str, default='none',
                        choices=['none', 'fixed', 'global', 'fuzzy'])
    parser.add_argument('--fuzzy_decomp_fixed_scale', type=int, default=1)
    parser.add_argument('--fuzzy_decomp_temperature', type=float, default=1.0)
    parser.add_argument('--fuzzy_decomp_competence_weight', type=float, default=0.0)
    parser.add_argument('--fuzzy_decomp_competence_temperature', type=float, default=0.1)
    parser.add_argument('--fuzzy_decomp_reliability_stage', type=int, default=2,
                        choices=[1, 2])
    parser.add_argument('--fuzzy_decomp_reliability_max', type=float, default=1.0)
    parser.add_argument('--fuzzy_decomp_reliability_init', type=float, default=0.05)
    parser.add_argument('--fuzzy_decomp_reliability_reset', type=float, default=-1.0,
                        help='reset reliability after loading stage 1; negative disables')
    parser.add_argument('--fuzzy_decomp_fixed_reliability', type=float, default=-1.0,
                        help='fixed endpoint reliability in [0,1]; negative learns rho')
    parser.add_argument('--fuzzy_decomp_rho_mode', type=str, default='learnable_mse',
                        choices=['learnable_mse', 'fixed_zero', 'fixed_one',
                                 'fixed_robust'])
    parser.add_argument('--fuzzy_decomp_robust_rho_path', type=str, default='')
    parser.add_argument('--fuzzy_inner_train_ratio', type=float, default=1.0)
    parser.add_argument('--fuzzy_save_last', action='store_true', default=False,
                        help='save the final epoch instead of validation-selected checkpoint')
    parser.add_argument('--fuzzy_decomp_reliability_weight', type=float, default=0.0)
    parser.add_argument('--fuzzy_decomp_basis_gate', action='store_true',
                        default=False)
    parser.add_argument('--fuzzy_decomp_basis_gate_weight', type=float, default=0.0)
    parser.add_argument('--fuzzy_decomp_stage1_checkpoint', type=str, default='')
    parser.add_argument('--fuzzy_decomp_basic_checkpoint', type=str, default='')
    parser.add_argument('--fuzzy_decomp_init_prior_from_basic', action='store_true',
                        default=False)
    parser.add_argument('--nested_band_mode', type=str, default='band',
                        choices=[
                            'static', 'learned_static', 'global', 'band',
                            'band_mono'
                        ])
    parser.add_argument('--nested_band_kernels', type=str, default='13,25,49')
    parser.add_argument('--nested_band_mono_weight', type=float, default=0.0)
    parser.add_argument(
        '--fibra_ablation', type=str, default='full',
        choices=[
            'full', 'no_allocation', 'static_prior', 'shared_allocation',
            'no_last_level', 'single_band', 'bias_only',
            'fixed_antecedent', 'shuffled_descriptors', 'hard_assignment',
            'no_prior',
        ],
        help='FiBRA mechanism ablation; full preserves the published model',
    )
    parser.add_argument('--role_rank_weight', type=float, default=0.0,
                        help='weight for reconstruction-role counterfactual ranking loss')
    parser.add_argument('--role_rank_margin', type=float, default=0.05,
                        help='minimum absolute normalized endpoint advantage used by role ranking')
    parser.add_argument('--role_rank_temperature', type=float, default=0.10,
                        help='pairwise logistic temperature for role ranking')
    parser.add_argument('--role_rank_shuffle_target', action='store_true', default=False,
                        help='shuffle role targets within band-channel cells as a control')
    parser.add_argument('--fuzzy_operator_null_prior', type=float, default=0.0,
                        help='initial logit prior for null-dynamics operators in dynamic-operator fuzzy models')
    parser.add_argument('--fuzzy_operator_dynamic_prior', type=float, default=0.0,
                        help='initial logit prior for active dynamic operators in dynamic-operator fuzzy models')
    parser.add_argument('--fuzzy_operator_risk_gamma', type=float, default=1.0,
                        help='strength of robust-dynamic evidence calibration in risk-aware fuzzy operator models')
    parser.add_argument('--fuzzy_operator_pseudofuture_path', type=str, default='',
                        help='pseudo-future robust fuzzy rule json for operator fuzzy models')
    parser.add_argument('--fuzzy_operator_freeze_pseudofuture_rules', action='store_true',
                        default=False,
                        help='freeze pseudo-future robust fuzzy evidence rules after initialization')
    parser.add_argument('--fuzzy_operator_mechanism_weight', type=float, default=0.0,
                        help='weight for train-only pseudo-future operator responsibility regularization')
    parser.add_argument('--fuzzy_operator_mechanism_temperature', type=float, default=0.05,
                        help='temperature for pseudo-future operator responsibility regularization')
    parser.add_argument('--causal_anchor_lags', type=str, default='24,48,96')
    parser.add_argument('--causal_anchor_rank', type=int, default=4)
    parser.add_argument('--causal_anchor_last_bias', type=float, default=2.0)
    parser.add_argument('--channel_consequent_rank', type=int, default=4)
    parser.add_argument('--channel_consequent_scale', type=float, default=1.0)
    parser.add_argument('--channel_consequent_gate_init', type=float, default=0.1)
    parser.add_argument('--channel_consequent_clusters', type=int, default=8)
    parser.add_argument('--channel_consequent_cluster_temperature', type=float, default=1.0)
    parser.add_argument('--propagation_graph_path', type=str, default='')
    parser.add_argument('--propagation_gate_init', type=float, default=0.1)
    parser.add_argument('--propagation_rule_init', type=str, default='identity',
                        choices=['identity', 'uniform'])
    parser.add_argument('--fuzzy_decomp_channel_wise', action='store_true',
                        default=False)
    parser.add_argument('--fuzzy_decomp_routing', type=str, default='basic',
                        choices=['basic', 'horizon', 'cross_channel', 'combined',
                                 'spectral', 'reliable', 'endpoint_reliable',
                                 'mlp_gate', 'mahalanobis', 'rule_consequent',
                                 'rule_consequent_segment'])
    parser.add_argument('--fuzzy_decomp_segments', type=int, default=4)
    parser.add_argument('--fuzzy_decomp_num_rules', type=int, default=6)
    parser.add_argument('--fuzzy_decomp_freeze_antecedent', action='store_true',
                        default=False,
                        help='freeze fuzzy decomposition rule centers, widths, and metrics after train-stat initialization')
    parser.add_argument('--fuzzy_decomp_mlp_hidden', type=int, default=16)
    parser.add_argument('--fuzzy_decomp_bias_init', type=str, default='random',
                        choices=['zero', 'random'])
    parser.add_argument('--fuzzy_decomposition_bank', type=str, default='ma',
                        choices=['ma', 'multibasis'])
    parser.add_argument('--fuzzy_decomposition_period', type=int, default=24)
    parser.add_argument('--phase_decomp_period', type=int, default=24,
                        choices=[7, 24, 96, 144],
                        help='calendar phase bins for PhaseDecomposedDLinear')
    parser.add_argument('--structural_phase_expert_mode', type=str,
                        default='invariant',
                        choices=['invariant', 'fixed', 'conditional'],
                        help='fixed semantic mode for StructuralPhaseExpertDLinear')
    parser.add_argument('--fpd_mode', type=str, default='fuzzy',
                        choices=['conditional', 'global', 'fuzzy'])
    parser.add_argument('--fpd_drift_scale', type=float, default=0.0104166667,
                        help='phase-bin drift per forecast step')
    parser.add_argument('--fpd_temperature', type=float, default=0.25)
    parser.add_argument('--hfp_orthogonal', action='store_true', default=False)
    parser.add_argument('--u3_router_mode', type=str, default='uncertainty',
                        choices=['invariant_only', 'uniform', 'input',
                                 'uncertainty'])
    parser.add_argument('--u3_segments', type=int, default=4)
    parser.add_argument('--u3_hidden', type=int, default=16)
    parser.add_argument('--u3_temperature', type=float, default=1.0)
    parser.add_argument('--u3_nll_weight', type=float, default=0.1)
    parser.add_argument('--u4_regret_mode', type=str, default='regret_fuzzy',
                        choices=['regret_neural', 'regret_fuzzy'])
    parser.add_argument('--u4_expert_checkpoint', type=str, default='')
    parser.add_argument('--u4_hidden', type=int, default=16)
    parser.add_argument('--u4_regret_weight', type=float, default=1.0)
    parser.add_argument('--srf_rules', type=int, default=6)
    parser.add_argument('--srf_target_temperature', type=float, default=1.0)
    parser.add_argument('--srf_target_mode', type=str, default='magnitude',
                        choices=['magnitude', 'rank'])
    parser.add_argument('--srf_router_objective', type=str,
                        default='relative_risk',
                        choices=['relative_risk', 'mixture_mse', 'hybrid'])
    parser.add_argument('--srf_info_weight', type=float, default=1.0)
    parser.add_argument('--srf_reliability_weight', type=float, default=1.0)
    parser.add_argument('--srf_expert_weight', type=float, default=0.1)
    parser.add_argument('--srf_info_warmup_epochs', type=int, default=5)
    parser.add_argument('--fcp_temperature', type=float, default=0.25)
    parser.add_argument('--fcp_amplitude_delta', type=float, default=0.25)
    parser.add_argument('--fcp_level_delta', type=float, default=0.25)
    parser.add_argument('--fcp_phase_shift', type=int, default=2)
    parser.add_argument('--fro_lags', type=str, default='1,6,24',
                        help='comma-separated lags for FuzzyRelationOperatorDLinear')
    parser.add_argument('--fro_hidden', type=int, default=32,
                        help='operator router hidden size for FuzzyRelationOperatorDLinear')
    parser.add_argument('--fro_delta_scale', type=float, default=0.2,
                        help='maximum self-operator modulation scale')
    parser.add_argument('--fro_cross_scale', type=float, default=0.1,
                        help='maximum cross-relation modulation scale')
    parser.add_argument('--fro_fuzzy_width', type=float, default=0.35,
                        help='width of signed fuzzy relation memberships')
    parser.add_argument('--fro_delta_init', type=float, default=0.05,
                        help='xavier gain for operator adaptation branches')
    parser.add_argument('--fro_segments', type=int, default=4,
                        help='forecast horizon segments for segment fuzzy operator')
    parser.add_argument('--fro_rank', type=int, default=2,
                        help='low-rank bases for low-rank fuzzy operator delta')
    parser.add_argument('--fro_segment_scale', type=float, default=0.25,
                        help='residual segment modulation scale')
    parser.add_argument('--fro_bank_scale', type=float, default=0.05,
                        help='residual signed context bank scale')
    parser.add_argument('--fro_reliability_floor', type=float, default=0.25,
                        help='minimum fuzzy operator reliability shrinkage')
    parser.add_argument('--fro_reliability_power', type=float, default=1.0,
                        help='power transform for fuzzy relation reliability')
    parser.add_argument('--fro_horizon_lag_targets', type=str, default='',
                        help='comma-separated lag targets for horizon-calibrated fuzzy evidence')
    parser.add_argument('--fro_centers', type=str,
                        default='-0.3774,-0.1542,0.0,0.2109,0.5509',
                        help='ordered fuzzy relation centers: sn,mn,weak,mp,sp')
    parser.add_argument('--fro_relation_dropout', type=float, default=0.0,
                        help='probability of replacing relation state with weak state')
    parser.add_argument('--fro_uncertainty_power', type=float, default=1.0,
                        help='power transform for relation entropy regularization')
    parser.add_argument('--fuzzy_aux_loss_weight', type=float, default=0.0,
                        help='generic auxiliary loss weight for fuzzy models')
    parser.add_argument('--fro_operator_scale', type=float, default=0.10,
                        help='operator perturbation scale for fuzzy regime mixture')
    parser.add_argument('--fro_mixture_temperature', type=float, default=1.0,
                        help='softmax temperature for fuzzy regime operator mixture')
    parser.add_argument('--fro_mixture_self_bias', type=float, default=1.5,
                        help='initial self-operator bias for fuzzy regime mixture')
    parser.add_argument('--fro_granules', type=int, default=3,
                        help='number of fuzzy channel granules')
    parser.add_argument('--fro_granule_temperature', type=float, default=1.0,
                        help='temperature for fuzzy channel granule memberships')
    parser.add_argument('--fro_evidence_width', type=float, default=0.35,
                        help='width for fuzzy temporal channel-evidence stability')
    parser.add_argument('--frso_lags', type=str, default='0,1,6,24',
                        help='lag set for FRSO-Net fuzzy relational state operator')
    parser.add_argument('--frso_states', type=int, default=6,
                        help='number of fuzzy dynamic states for FRSO-Net')
    parser.add_argument('--frso_state_dim', type=int, default=8,
                        help='dynamic state descriptor dimension for FRSO-Net')
    parser.add_argument('--frso_relation_scale', type=float, default=0.10,
                        help='signed fuzzy relation scale for FRSO-Net')
    parser.add_argument('--cip_lags', type=str, default='1,6,24',
                        help='lags for conditional-increment predictive evidence')
    parser.add_argument('--cip_relation_mode', type=str, default='partial',
                        choices=['partial', 'raw'],
                        help='conditional partial correlation or raw lag correlation')
    parser.add_argument('--cip_centers', type=str,
                        default='-0.6,-0.25,0,0.25,0.6',
                        help='signed fuzzy centers for conditional relations')
    parser.add_argument('--cip_width', type=float, default=0.25,
                        help='membership width for conditional relations')
    parser.add_argument('--cip_cross_scale', type=float, default=0.10,
                        help='fixed scale of the conditional relation operator')
    parser.add_argument('--fop_relation_path', type=str, default='',
                        help='train-only fuzzy operator-equivalence JSON')
    parser.add_argument('--fop_membership_mode', type=str, default='lower',
                        choices=['lower', 'midpoint', 'upper', 'uniform'],
                        help='interval membership used for operator pooling')
    parser.add_argument('--fop_columns', type=str,
                        default='HUFL,HULL,MUFL,MULL,LUFL,LULL,OT',
                        help='expected channel order in operator relation file')
    parser.add_argument('--frra_role', type=str, default='diagonal',
                        choices=['diagonal', 'offdiag', 'joint'],
                        help='relation-effect block enabled in role audit')
    parser.add_argument('--frra_relation_control', type=str, default='true',
                        choices=['true', 'shuffled', 'constant'],
                        help='relation evidence control for role audit')
    parser.add_argument('--frra_delta_scale', type=float, default=0.10,
                        help='fixed relation-operator audit scale')
    parser.add_argument('--fro_relation_control', type=str, default='true',
                        choices=['true', 'shuffled', 'zero'],
                        help='mechanism control for calibrated LightFuzzy evidence')
    parser.add_argument('--fsp_factors', type=int, default=2,
                        help='number of fuzzy shared predictive factors')
    parser.add_argument('--fsp_dim', type=int, default=32,
                        help='prediction representation dimension for FSP-DLinear')
    parser.add_argument('--fsp_mode', type=str, default='dynamic',
                        choices=['dynamic', 'uniform', 'static', 'hard', 'shuffled'],
                        help='membership control for FuzzySharedPrivateDLinear')
    parser.add_argument('--fsp_temperature', type=float, default=0.2,
                        help='soft fuzzy membership temperature for FSP-DLinear')
    parser.add_argument('--fsp_eps', type=float, default=1e-4,
                        help='ridge epsilon for fuzzy shared-subspace projection')
    parser.add_argument('--fcoal_atoms', type=int, default=4,
                        help='number of learned prediction atoms for ChannelCoalitionDLinear')
    parser.add_argument('--fcoal_mode', type=str, default='choquet',
                        choices=['linear', 'additive', 'choquet', 'choquet_shuffled'],
                        help='channel coalition aggregation mode')
    parser.add_argument('--fcoal_scale', type=float, default=0.1,
                        help='residual scale for channel coalition branch')
    parser.add_argument('--frcal_mode', type=str, default='cross_fis',
                        choices=['self_fis', 'cross_fis', 'mlp',
                                 'cross_sample', 'mismatch'],
                        help='relative calibration control for FuzzyRelativeCalibrationDLinear')
    parser.add_argument('--frcal_recent', type=int, default=24,
                        help='recent-window length for fuzzy relative calibration')
    parser.add_argument('--frcal_scale', type=float, default=0.2,
                        help='maximum multiplicative delta calibration scale')
    parser.add_argument('--fse_mode', type=str, default='fuzzy',
                        choices=['fuzzy', 'mlp', 'shuffle_error', 'zero_error'],
                        help='self-error state control for FuzzySelfErrorDLinear')
    parser.add_argument('--fse_probe_len', type=int, default=24,
                        help='visible-window pseudo-future length for FuzzySelfErrorDLinear')
    parser.add_argument('--fse_segments', type=int, default=4,
                        help='horizon calibration segments for FuzzySelfErrorDLinear')
    parser.add_argument('--fse_scale', type=float, default=0.2,
                        help='maximum multiplicative delta calibration scale')
    parser.add_argument('--pfs_checkpoint', type=str, default='',
                        help='DLinear checkpoint for predictive-factor support audit')
    parser.add_argument('--pfs_mode', type=str, default='true',
                        choices=['self', 'true', 'shuffled', 'cross_sample',
                                 'constant'],
                        help='channel-factor support control')
    parser.add_argument('--pfs_seasonal_rank', type=int, default=32,
                        help='seasonal predictive-factor rank')
    parser.add_argument('--pfs_trend_rank', type=int, default=4,
                        help='trend predictive-factor rank')
    parser.add_argument('--pfs_scale', type=float, default=0.2,
                        help='maximum factor-coefficient adaptation')
    parser.add_argument('--sfa_mode', type=str, default='fuzzy',
                        choices=['none', 'linear', 'fuzzy', 'shuffled'],
                        help='Sparse Fuzzy-ANOVA interaction control')
    parser.add_argument('--sfa_patches', type=int, default=4,
                        help='patch count for Sparse Fuzzy-ANOVA')
    parser.add_argument('--sfa_segments', type=int, default=4,
                        help='horizon interaction segments')
    parser.add_argument('--sfa_scale', type=float, default=0.2,
                        help='interaction effect scale')
    parser.add_argument('--fpsi_mode', type=str, default='quantifier',
                        choices=['static', 'self', 'mean', 'quantifier',
                                 'shuffled'],
                        help='predictive-state evidence control')
    parser.add_argument('--fpsi_states', type=int, default=4,
                        help='learned predictive-state dimensions')
    parser.add_argument('--fpsi_rank', type=int, default=2,
                        help='rank of each centered state operator atom')
    parser.add_argument('--fps_mode', type=str, default='fis',
                        choices=['static', 'constant', 'self', 'mean', 'fis',
                                 'cross_sample'],
                        help='strict FPS-DLinear state inference control')
    parser.add_argument('--fps_evidence_dim', type=int, default=4,
                        help='trend/seasonal predictive evidence width')
    parser.add_argument('--fps_state_dim', type=int, default=4,
                        help='fuzzy predictive-state dimensions')
    parser.add_argument('--fps_operator_rank', type=int, default=4,
                        help='shared dynamic operator rank')
    parser.add_argument('--fps_mean_momentum', type=float, default=0.99,
                        help='running fuzzy-state mean momentum')
    parser.add_argument('--ifr_mode', type=str, default='ifr',
                        choices=['static', 'sigmoid', 'evidential', 'ifr',
                                 'shared', 'shuffled', 'residual',
                                 'residual_shuffled'],
                        help='IFR-DLinear relation control')
    parser.add_argument('--ifr_relation_dim', type=int, default=8,
                        help='component relation projection width')
    parser.add_argument('--ifr_tsk_mode', type=str, default='true',
                        choices=['static', 'self', 'true', 'shuffled'],
                        help='relation-environment TSK control')
    parser.add_argument('--ifr_tsk_relation_dim', type=int, default=8,
                        help='learned component relation dimension')
    parser.add_argument('--ifr_tsk_rank', type=int, default=2,
                        help='rank of supportive/non-supportive self operators')
    parser.add_argument('--ifr_tsk_scale', type=float, default=0.2,
                        help='maximum low-rank self-operator deformation scale')
    parser.add_argument('--frd_mode', type=str, default='true',
                        choices=['dlinear', 'fixed', 'true',
                                 'channel_shuffled', 'time_shuffled', 'uniform'],
                        help='fixed spectral relational decomposition control')
    parser.add_argument('--frd_bands', type=int, default=4,
                        help='number of fixed spectral relation bands')
    parser.add_argument('--frd_subwindows', type=int, default=4,
                        help='subwindows used for relation stability evidence')
    parser.add_argument('--fra_mode', type=str, default='matched',
                        choices=['self', 'matched', 'generic', 'swapped',
                                 'shuffled'],
                        help='minimal FRA-Net relation-action control')
    parser.add_argument('--fra_patch_len', type=int, default=12,
                        help='FRA-Net patch length')
    parser.add_argument('--fra_dim', type=int, default=32,
                        help='FRA-Net patch representation width')
    parser.add_argument('--fra_max_lag', type=int, default=3,
                        help='maximum candidate lag in patches')
    parser.add_argument('--fra_rho_max', type=float, default=0.2,
                        help='maximum bounded relation correction')

    # TimeFilter
    parser.add_argument('--alpha', type=float, default=0.1, help='KNN for Graph Construction')
    parser.add_argument('--top_p', type=float, default=0.5, help='Dynamic Routing in MoE')
    parser.add_argument('--pos', type=int, choices=[0, 1], default=1, help='Positional Embedding. Set pos to 0 or 1')

    # APP-FM specific arguments
    parser.add_argument('--lambda_fm', type=float, default=1.0, help='weight for flow matching loss')
    parser.add_argument('--lambda_end', type=float, default=1.0, help='weight for endpoint prediction loss')
    parser.add_argument('--lambda_src', type=float, default=1.0, help='weight for source prediction loss')
    parser.add_argument('--n_ode_steps_train', type=int, default=5, help='number of ODE integration steps during training')
    parser.add_argument('--n_ode_steps_eval', type=int, default=10, help='number of ODE integration steps during evaluation')
    parser.add_argument('--path_type', type=str, default='adaptive', help='path type: adaptive, linear')
    parser.add_argument('--context_dim', type=int, default=128, help='context vector dimension')
    parser.add_argument('--time_embed_dim', type=int, default=64, help='time embedding dimension')
    parser.add_argument('--vf_hidden_dim', type=int, default=256, help='velocity field MLP hidden dimension')
    parser.add_argument('--no_context_conditioning', action='store_true', default=False, help='ablation: remove context conditioning from path')
    parser.add_argument('--no_horizon_conditioning', action='store_true', default=False, help='ablation: remove horizon conditioning from path')
    parser.add_argument('--no_endpoint_loss', action='store_true', default=False, help='ablation: remove endpoint prediction loss')

    # TSKDLinear / FuzzyDLinear specific arguments
    parser.add_argument('--fuzzy_num_rules', type=int, default=4, help='number of fuzzy rules for TSKDLinear')
    parser.add_argument('--fuzzy_temperature', type=float, default=1.0, help='softmax temperature for fuzzy membership')
    parser.add_argument('--fuzzy_init_scale', type=float, default=1e-3, help='init std for delta weights')
    parser.add_argument('--fuzzy_eps', type=float, default=1e-6, help='epsilon for numerical stability')
    parser.add_argument('--fuzzy_base_checkpoint', type=str, default='',
                        help='optional DLinear checkpoint used to initialize the base branch')
    parser.add_argument('--fuzzy_freeze_base', action='store_true', default=False,
                        help='freeze the pretrained DLinear base and train only fuzzy residual parameters')
    parser.add_argument('--fuzzy_freeze_global', action='store_true', default=False,
                        help='freeze pretrained global DLinear adaptation during specialist training')
    parser.add_argument('--fuzzy_reset_local', action='store_true', default=False,
                        help='reset fuzzy local consequents after loading a core checkpoint')
    parser.add_argument('--fuzzy_center_delta', action='store_true', default=False,
                        help='center rule memberships so uniform routing produces zero residual')
    parser.add_argument('--fuzzy_consequent_rank', type=int, default=0,
                        help='rank of the smooth DLinear kernel manifold; 0 keeps independent rule kernels')
    parser.add_argument('--fuzzy_hybrid_ridge', action='store_true', default=False,
                        help='alternate antecedent gradient updates with exact training-set ridge solves for consequents')
    parser.add_argument('--fuzzy_ridge_lambda', type=float, default=0.1,
                        help='ridge penalty for the leading orthogonal fuzzy state basis')
    parser.add_argument('--fuzzy_ridge_rank_decay', type=float, default=10.0,
                        help='multiplicative ridge penalty increase for each higher fuzzy state basis')
    parser.add_argument('--fuzzy_ridge_gcv', action='store_true', default=False,
                        help='select the global ridge scale by training-set generalized cross-validation')
    parser.add_argument('--fuzzy_ridge_candidates', type=str,
                        default='0.01,0.1,1,10,100,1000',
                        help='comma-separated ridge scales considered by training-set GCV')
    parser.add_argument('--fuzzy_ridge_gcv_ranks', type=str, default='1,2,3',
                        help='comma-separated effective fuzzy ranks considered by training-set GCV')
    parser.add_argument('--fuzzy_ridge_gcv_tolerance', type=float, default=0.0,
                        help='relative GCV tolerance for selecting the simplest near-optimal fuzzy rank')
    parser.add_argument('--fuzzy_ridge_interval', type=int, default=1,
                        help='epochs between training-set ridge consequent updates')
    parser.add_argument('--fuzzy_seasonal_horizon_smooth', type=float, default=0.0,
                        help='second-difference smoothing strength for ridge-solved seasonal kernels')
    parser.add_argument('--fuzzy_weight_decay', type=float, default=0.0,
                        help='weight decay for trainable TSKDLinear residual parameters')
    parser.add_argument('--fuzzy_preserve_base', action='store_true', default=False,
                        help='include the initialized base model in early-stopping candidates')
    parser.add_argument('--fuzzy_channel_routing', action='store_true', default=False,
                        help='compute a separate fuzzy membership vector for every input channel')
    parser.add_argument('--fuzzy_normalize_residual', action='store_true', default=False,
                        help='learn the fuzzy residual in a reversible per-window normalized space')
    parser.add_argument('--fuzzy_normalize_router', action='store_true', default=False,
                        help='route normalized window shapes while keeping consequents on the original scale')
    parser.add_argument('--fuzzy_dynamic_channel_mask', type=str, default='',
                        help='comma-separated dynamic channel scales, for example 1,1,1,1,0,0,1')
    parser.add_argument('--fuzzy_channel_stress_weight', type=float, default=0.0,
                        help='penalty weight limiting unstable-channel dynamic RMS')
    parser.add_argument('--fuzzy_channel_stress_channels', type=str, default='4,5',
                        help='comma-separated zero-based channels constrained by dynamic stress')
    parser.add_argument('--fuzzy_channel_stress_ratio', type=float, default=1.0,
                        help='maximum stressed-channel RMS relative to stable-channel mean RMS')
    parser.add_argument('--fuzzy_multiscale_router', action='store_true', default=False,
                        help='use trend, volatility, periodicity and frequency descriptors at multiple scales')
    parser.add_argument('--fuzzy_dimensionless_router', action='store_true', default=False,
                        help='use bounded dimensionless regime descriptors without per-sample LayerNorm')
    parser.add_argument('--fuzzy_seasonality_router', action='store_true', default=False,
                        help='route DLinear kernels only by seasonal-to-trend energy ratio')
    parser.add_argument('--fuzzy_latent_router', action='store_true', default=False,
                        help='project dimensionless window states onto one ordered fuzzy regime axis')
    parser.add_argument('--fuzzy_dynamics_router', action='store_true', default=False,
                        help='route by local linear dynamics and decomposition uncertainty')
    parser.add_argument('--fuzzy_structured_rank', type=int, default=0,
                        help='rank of fixed-basis structured fuzzy kernel corrections')
    parser.add_argument('--fuzzy_kernel_tangent', action='store_true', default=False,
                        help='restrict fuzzy consequents to local deformations of pretrained DLinear kernels')
    parser.add_argument('--fuzzy_operator_mixture', action='store_true', default=False,
                        help='use fuzzy memberships to mix complete DLinear operators before prediction')
    parser.add_argument('--fuzzy_operator_rank', type=int, default=0,
                        help='fixed cosine-basis rank for fuzzy operator variation; 0 uses full operators')
    parser.add_argument('--fuzzy_manifold_rank', type=int, default=0,
                        help='rank of learned shared DLinear operator directions')
    parser.add_argument('--fuzzy_manifold_orthogonal_weight', type=float, default=0.0,
                        help='orthogonality weight for learned operator directions')
    parser.add_argument('--fuzzy_manifold_checkpoint', type=str, default='',
                        help='optional full-consequent TSK checkpoint used to initialize the operator manifold by PCA')
    parser.add_argument('--fuzzy_manifold_copy_antecedent', action='store_true', default=False,
                        help='copy the matched fuzzy antecedent from the manifold initialization checkpoint')
    parser.add_argument('--fuzzy_manifold_coordinate_epochs', type=int, default=0,
                        help='initial epochs that train manifold coordinates with basis and antecedent frozen')
    parser.add_argument('--fuzzy_manifold_router_epochs', type=int, default=0,
                        help='following epochs that train only the fuzzy antecedent')
    parser.add_argument('--fuzzy_manifold_basis_lr_scale', type=float, default=1.0,
                        help='learning-rate multiplier for manifold basis parameters during refinement')
    parser.add_argument('--fuzzy_manifold_stage_diagnostics', action='store_true', default=False,
                        help='report TEST diagnostics for saved manifold stage boundaries without using them for selection')
    parser.add_argument('--fuzzy_temporal_batches', action='store_true', default=False,
                        help='keep training batches in chronological order')
    parser.add_argument('--fuzzy_quantile_init', action='store_true', default=False,
                        help='initialize one-dimensional fuzzy centers from training descriptor quantiles')
    parser.add_argument('--fuzzy_hierarchical', action='store_true', default=False,
                        help='decompose fuzzy consequents into shared maps and zero-mean channel deviations')
    parser.add_argument('--fuzzy_global_adaptation', action='store_true', default=False,
                        help='add identifiable global seasonal/trend DLinear kernel adaptation')
    parser.add_argument('--fuzzy_identifiable_operator', action='store_true', default=False,
                        help='split a pretrained centered TSK operator into a fixed global map and zero-mean fuzzy dynamics')
    parser.add_argument('--fuzzy_core_checkpoint', type=str, default='',
                        help='pretrained full-consequent TSK checkpoint used for identifiable operator initialization')
    parser.add_argument('--fuzzy_identifiable_train_scope', type=str, default='joint',
                        choices=['joint', 'amplitude', 'antecedent'],
                        help='trainable part of the identifiable fuzzy operator')
    parser.add_argument('--fuzzy_identifiable_amplitude_weight', type=float, default=0.0,
                        help='quadratic anchor keeping identifiable rule amplitudes near one')
    parser.add_argument('--fuzzy_identifiable_channel_amplitude', action='store_true', default=False,
                        help='use hierarchically shrunk rule-by-channel amplitudes')
    parser.add_argument('--fuzzy_identifiable_channel_weight', type=float, default=0.0,
                        help='shrinkage weight for channel amplitude deviations')
    parser.add_argument('--fuzzy_selective_adapter', action='store_true', default=False,
                        help='use a safe zero-consequent rule and one positive-trend DLinear specialist')
    parser.add_argument('--fuzzy_horizon_segments', type=int, default=1,
                        help='number of future segments with separate fuzzy memberships')
    parser.add_argument('--fuzzy_adaptive_decomposition', action='store_true', default=False,
                        help='replace fixed DLinear decomposition with a fuzzy multi-scale decomposition core')
    parser.add_argument('--fuzzy_decomposition_kernels', type=str, default='13,25,49',
                        help='comma-separated moving-average kernels for fuzzy decomposition')
    parser.add_argument('--fuzzy_decomposition_only', action='store_true', default=False,
                        help='test fuzzy decomposition with shared DLinear heads and no fuzzy consequent correction')
    parser.add_argument('--fuzzy_direct_scale_membership', action='store_true', default=False,
                        help='map ordered fuzzy rules directly to decomposition scales')
    parser.add_argument('--fuzzy_scale_prior_strength', type=float, default=0.0,
                        help='initial logit preference for the original moving-average scale')
    parser.add_argument('--fuzzy_scale_competence_weight', type=float, default=0.0,
                        help='weight for target-derived soft supervision of decomposition-scale membership')
    parser.add_argument('--fuzzy_scale_competence_temperature', type=float, default=0.15,
                        help='temperature for soft decomposition-scale competence labels')
    parser.add_argument('--fuzzy_uniform_weight', type=float, default=0.0,
                        help='weight for balanced average rule usage')
    parser.add_argument('--fuzzy_separation_weight', type=float, default=0.0,
                        help='weight for separating fuzzy antecedent centers')
    parser.add_argument('--fuzzy_sharpness_weight', type=float, default=0.0,
                        help='weight for low conditional entropy of fuzzy memberships')
    parser.add_argument('--fuzzy_specialist_weight', type=float, default=0.0,
                        help='weight for membership-focused DLinear specialist training')
    parser.add_argument('--fuzzy_stability_weight', type=float, default=0.0,
                        help='weight for fuzzy gain variance across temporal sub-environments')
    parser.add_argument('--fuzzy_worst_gain_weight', type=float, default=0.0,
                        help='weight for non-positive worst temporal-environment gain')
    parser.add_argument('--fuzzy_stability_environments', type=int, default=4,
                        help='temporal sub-environments per chronological training batch')
    parser.add_argument('--fuzzy_env_consensus_grad', action='store_true', default=False,
                        help='replace fuzzy consequent gradients by cross-environment consensus gradients')
    parser.add_argument('--fuzzy_env_consensus_threshold', type=float, default=0.0,
                        help='minimum cosine agreement with the mean environment gradient')
    parser.add_argument('--fuzzy_rule_amplitude', action='store_true', default=False,
                        help='learn one scalar amplitude per fuzzy rule after directions are formed')
    parser.add_argument('--fuzzy_rule_amplitude_weight', type=float, default=0.0,
                        help='quadratic anchor keeping generic fuzzy rule amplitudes near one')
    parser.add_argument('--fuzzy_direction_birth_epochs', type=int, default=0,
                        help='epochs used to grow fuzzy directions before freezing them')
    parser.add_argument('--fuzzy_direction_env_std_weight', type=float, default=1.0,
                        help='weight of internal train-environment loss std in direction birth selection')
    parser.add_argument('--fuzzy_calibrate_residual', action='store_true', default=False,
                        help='fit a global fuzzy residual scale on the validation split')
    parser.add_argument('--fuzzy_calibration_max_scale', type=float, default=2.0,
                        help='upper bound for validation-fitted fuzzy residual scale')
    parser.add_argument('--fuzzy_calibrate_channels', action='store_true', default=False,
                        help='fit safe per-channel residual scales before validation selection')
    parser.add_argument('--fuzzy_channel_calibration_max_scale', type=float, default=1.0,
                        help='upper bound for validation-fitted channel residual scales')
    parser.add_argument('--fuzzy_coverage_tau', type=float, default=0.1,
                        help='positive firing-coverage scale for coverage-aware FiBRA')

    args = parser.parse_args()
    if args.experiment_seed >= 0:
        random.seed(args.experiment_seed)
        np.random.seed(args.experiment_seed)
        torch.manual_seed(args.experiment_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.experiment_seed)
    if torch.cuda.is_available() and args.use_gpu:
        args.device = torch.device('cuda:{}'.format(args.gpu))
        print('Using GPU')
    else:
        if hasattr(torch.backends, "mps"):
            args.device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
        else:
            args.device = torch.device("cpu")
        print('Using cpu or mps')

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        device_ids = args.devices.split(',')
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]

    print('Args in experiment:')
    print_args(args)


    if args.model == 'APPFM':
        from exp.exp_appfm import Exp_APPFM
        Exp = Exp_APPFM
    elif args.task_name == 'long_term_forecast':
        from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
        Exp = Exp_Long_Term_Forecast
    elif args.task_name == 'short_term_forecast':
        from exp.exp_short_term_forecasting import Exp_Short_Term_Forecast
        Exp = Exp_Short_Term_Forecast
    elif args.task_name == 'imputation':
        from exp.exp_imputation import Exp_Imputation
        Exp = Exp_Imputation
    elif args.task_name == 'anomaly_detection':
        from exp.exp_anomaly_detection import Exp_Anomaly_Detection
        Exp = Exp_Anomaly_Detection
    elif args.task_name == 'classification':
        from exp.exp_classification import Exp_Classification
        Exp = Exp_Classification
    elif args.task_name == 'zero_shot_forecast':
        from exp.exp_zero_shot_forecasting import Exp_Zero_Shot_Forecast
        Exp = Exp_Zero_Shot_Forecast
    else:
        from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
        Exp = Exp_Long_Term_Forecast

    if args.is_training:
        for ii in range(args.itr):
            # setting record of experiments
            exp = Exp(args)  # set experiments
            setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_expand{}_dc{}_fc{}_eb{}_dt{}_{}_{}'.format(
                args.task_name,
                args.model_id,
                args.model,
                args.data,
                args.features,
                args.seq_len,
                args.label_len,
                args.pred_len,
                args.d_model,
                args.n_heads,
                args.e_layers,
                args.d_layers,
                args.d_ff,
                args.expand,
                args.d_conv,
                args.factor,
                args.embed,
                args.distil,
                args.des, ii)
            
            # Override setting for specific model to ensure proper checkpoint naming and logging
            if args.model == 'MambaSingleLayer' and args.task_name == 'classification':
                setting = f'{args.task_name}_CLS_{args.model_id}_{args.model}_{args.data}_ft{args.features}' \
                        + f'_sl{args.seq_len}_ll{args.label_len}_pl{args.pred_len}_dm{args.d_model}_ds{args.d_ff}' \
                        + f'_expand{args.expand}_dc{args.d_conv}_nk{args.num_kernels}' \
                        + f'_tvdt{int(args.tv_dt)}_tvB{int(args.tv_B)}_tvC{int(args.tv_C)}_useD{int(args.use_D)}_{args.des}_{ii}'

            print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
            exp.train(setting)

            if not args.skip_final_test:
                print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
                exp.test(setting)
            if args.use_gpu:
                if args.gpu_type == 'mps':
                    if hasattr(torch.backends.mps, 'empty_cache'):
                        torch.backends.mps.empty_cache()
                elif args.gpu_type == 'cuda':
                    torch.cuda.empty_cache()
    else:
        exp = Exp(args)  # set experiments
        ii = 0
        setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_expand{}_dc{}_fc{}_eb{}_dt{}_{}_{}'.format(
            args.task_name,
            args.model_id,
            args.model,
            args.data,
            args.features,
            args.seq_len,
            args.label_len,
            args.pred_len,
            args.d_model,
            args.n_heads,
            args.e_layers,
            args.d_layers,
            args.d_ff,
            args.expand,
            args.d_conv,
            args.factor,
            args.embed,
            args.distil,
            args.des, ii)
        
        # Override setting for specific model to ensure proper checkpoint naming and logging
        if args.model == 'MambaSingleLayer' and args.task_name == 'classification':
            setting = f'{args.task_name}_CLS_{args.model_id}_{args.model}_{args.data}_ft{args.features}' \
                    + f'_sl{args.seq_len}_ll{args.label_len}_pl{args.pred_len}_dm{args.d_model}_ds{args.d_ff}' \
                    + f'_expand{args.expand}_dc{args.d_conv}_nk{args.num_kernels}' \
                    + f'_tvdt{int(args.tv_dt)}_tvB{int(args.tv_B)}_tvC{int(args.tv_C)}_useD{int(args.use_D)}_{args.des}_{ii}'

        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        exp.test(setting, test=1)
        if args.use_gpu:
            if args.gpu_type == 'mps':
                if hasattr(torch.backends.mps, 'empty_cache'):
                    torch.backends.mps.empty_cache()
            elif args.gpu_type == 'cuda':
                torch.cuda.empty_cache()
