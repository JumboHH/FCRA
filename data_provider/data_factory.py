from data_provider.data_loader import Dataset_ETT_hour, Dataset_ETT_minute, Dataset_Custom, Dataset_Solar, Dataset_M4, PSMSegLoader, \
    MSLSegLoader, SMAPSegLoader, SMDSegLoader, SWATSegLoader, UEAloader
from data_provider.uea import collate_fn
import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler, Subset

data_dict = {
    'ETTh1': Dataset_ETT_hour,
    'ETTh2': Dataset_ETT_hour,
    'ETTm1': Dataset_ETT_minute,
    'ETTm2': Dataset_ETT_minute,
    'custom': Dataset_Custom,
    'Solar': Dataset_Solar,
    'm4': Dataset_M4,
    'PSM': PSMSegLoader,
    'MSL': MSLSegLoader,
    'SMAP': SMAPSegLoader,
    'SMD': SMDSegLoader,
    'SWAT': SWATSegLoader,
    'UEA': UEAloader
}


_LOADER_SEED_OFFSETS = {
    'train': 0,
    'val': 1_000_003,
    'test': 2_000_003,
    'TEST': 2_000_003,
}


def isolated_loader_generator(args, flag):
    """Return a split-local loader RNG without touching the global RNG.

    PyTorch's default RandomSampler consumes the global RNG.  If validation
    also shuffles, merely iterating the validation loader then changes the
    next training epoch's permutation.  A dedicated generator per split
    removes that accidental coupling while retaining deterministic seeds.
    """
    if not getattr(args, 'isolate_loader_rng', False):
        return None
    seed = getattr(args, 'experiment_seed', -1)
    if seed is None or seed < 0:
        seed = getattr(args, 'seed', 2021)
    generator = torch.Generator()
    generator.manual_seed(int(seed) + _LOADER_SEED_OFFSETS.get(flag, 3_000_003))
    return generator


class TemporalEnvironmentBatchSampler(Sampler):
    def __init__(self, dataset_size, batch_size, environments, seed=2021):
        self.dataset_size = dataset_size
        self.batch_size = batch_size
        self.environments = environments
        self.seed = seed
        self.epoch = 0
        self.boundaries = np.linspace(
            0, dataset_size, environments + 1, dtype=int)
        self.samples_per_environment = max(
            1, batch_size // environments)

    def __iter__(self):
        generator = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        environment_indices = []
        for environment in range(self.environments):
            indices = np.arange(
                self.boundaries[environment],
                self.boundaries[environment + 1],
            )
            generator.shuffle(indices)
            environment_indices.append(indices)

        batches = len(self)
        for batch in range(batches):
            combined = []
            for indices in environment_indices:
                start = batch * self.samples_per_environment
                positions = np.arange(
                    start,
                    start + self.samples_per_environment,
                ) % len(indices)
                combined.extend(indices[positions].tolist())
            yield combined

    def __len__(self):
        environment_sizes = np.diff(self.boundaries)
        return int(np.ceil(
            environment_sizes.max() /
            self.samples_per_environment
        ))


def data_provider(args, flag):
    Data = data_dict[args.data]
    timeenc = 0 if args.embed != 'timeF' else 1

    shuffle_flag = (
        (flag == 'train' and
         not getattr(args, 'fuzzy_temporal_batches', False)) or
        (flag == 'val' and getattr(args, 'legacy_eval_shuffle', False))
    )
    drop_last = False
    batch_size = args.batch_size
    freq = args.freq
    loader_generator = isolated_loader_generator(args, flag)

    if args.task_name == 'anomaly_detection':
        drop_last = False
        data_set = Data(
            args = args,
            root_path=args.root_path,
            win_size=args.seq_len,
            flag=flag,
        )
        print(flag, len(data_set))
        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last,
            generator=loader_generator)
        return data_set, data_loader
    elif args.task_name == 'classification':
        drop_last = False
        data_set = Data(
            args = args,
            root_path=args.root_path,
            flag=flag,
        )

        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last,
            collate_fn=lambda x: collate_fn(x, max_len=args.seq_len),
            generator=loader_generator,
        )
        return data_set, data_loader
    else:
        if args.data == 'm4':
            drop_last = False
        data_set = Data(
            args = args,
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            features=args.features,
            target=args.target,
            timeenc=timeenc,
            freq=freq,
            seasonal_patterns=args.seasonal_patterns
        )
        inner_ratio = getattr(args, 'fuzzy_inner_train_ratio', 1.0)
        if flag == 'train' and inner_ratio < 1.0:
            if not 0.0 < inner_ratio <= 1.0:
                raise ValueError('fuzzy_inner_train_ratio must be in (0, 1]')
            data_set = Subset(
                data_set, range(max(1, int(len(data_set) * inner_ratio))))
        print(flag, len(data_set))
        if flag == 'train' and getattr(
            args, 'fuzzy_temporal_batches', False
        ):
            data_loader = DataLoader(
                data_set,
                batch_sampler=TemporalEnvironmentBatchSampler(
                    len(data_set),
                    batch_size,
                    getattr(args, 'fuzzy_stability_environments', 4),
                    getattr(args, 'seed', 2021),
                ),
                num_workers=args.num_workers,
                generator=loader_generator,
            )
        else:
            data_loader = DataLoader(
                data_set,
                batch_size=batch_size,
                shuffle=shuffle_flag,
                num_workers=args.num_workers,
                drop_last=drop_last,
                generator=loader_generator)
        return data_set, data_loader
