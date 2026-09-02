"""Dataset-wrapper-aware class balancing for single-label UAV detection."""

from typing import Iterator, Optional, Sized

import torch
from mmengine.dist import get_dist_info, sync_random_seed
from torch.utils.data import Sampler

from mmyolo.registry import DATA_SAMPLERS


@DATA_SAMPLERS.register_module()
class UAVClassBalancedSampler(Sampler):
    """Sample UAV classes from an empirical/uniform mixture.

    The UAV COCO conversions contain one target category per image and are
    heavily dominated by fixed-wing examples.  A fully uniform sampler would
    repeat the rarest examples excessively, so this sampler interpolates
    between the observed class distribution and a uniform distribution.
    ``balance_ratio=0`` is ordinary empirical sampling and
    ``balance_ratio=1`` is fully class-uniform sampling.

    It unwraps ``MultiModalDataset`` before querying class ids because that
    wrapper intentionally exposes only the normal dataset interface.
    """

    def __init__(self,
                 dataset: Sized,
                 balance_ratio: float = 0.5,
                 seed: Optional[int] = None,
                 round_up: bool = True) -> None:
        if not 0.0 <= balance_ratio <= 1.0:
            raise ValueError(
                f'balance_ratio must be in [0, 1], got {balance_ratio}')

        self.rank, self.world_size = get_dist_info()
        self.dataset = dataset
        self.balance_ratio = float(balance_ratio)
        self.round_up = bool(round_up)
        self.epoch = 0
        self.seed = sync_random_seed() if seed is None else int(seed)

        if self.round_up:
            self.num_samples = (len(dataset) + self.world_size - 1) // self.world_size
            self.total_size = self.num_samples * self.world_size
        else:
            self.num_samples = (len(dataset) - self.rank + self.world_size - 1) // self.world_size
            self.total_size = len(dataset)

        label_dataset = self._find_label_dataset(dataset)
        classes = tuple(label_dataset.metainfo.get('classes', ()))
        if not classes:
            raise ValueError('UAVClassBalancedSampler requires dataset classes')

        class_to_indices = {index: [] for index in range(len(classes))}
        for index in range(len(dataset)):
            labels = set(int(label) for label in label_dataset.get_cat_ids(index))
            for label in labels:
                if label in class_to_indices:
                    class_to_indices[label].append(index)

        self.class_ids = [
            class_id for class_id, indices in class_to_indices.items()
            if indices
        ]
        if not self.class_ids:
            raise ValueError('UAVClassBalancedSampler found no labeled images')

        self.class_to_indices = {
            class_id: class_to_indices[class_id] for class_id in self.class_ids
        }
        counts = torch.tensor(
            [len(self.class_to_indices[class_id]) for class_id in self.class_ids],
            dtype=torch.double)
        empirical = counts / counts.sum()
        uniform = torch.full_like(empirical, 1.0 / len(self.class_ids))
        self.class_probabilities = (
            (1.0 - self.balance_ratio) * empirical +
            self.balance_ratio * uniform)

    @staticmethod
    def _find_label_dataset(dataset):
        """Unwrap datasets that preserve the original item indexing."""
        current = dataset
        for _ in range(8):
            if callable(getattr(current, 'get_cat_ids', None)):
                return current
            current = getattr(current, 'dataset', None)
            if current is None:
                break
        raise TypeError(
            'UAVClassBalancedSampler requires a dataset exposing get_cat_ids')

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        sampled_class_positions = torch.multinomial(
            self.class_probabilities,
            self.total_size,
            replacement=True,
            generator=generator)
        indices = torch.empty(self.total_size, dtype=torch.long)

        for class_position, class_id in enumerate(self.class_ids):
            positions = (sampled_class_positions == class_position).nonzero(
                as_tuple=False).flatten()
            if not len(positions):
                continue
            candidates = self.class_to_indices[class_id]
            offsets = torch.randint(
                len(candidates), (len(positions),), generator=generator)
            indices[positions] = torch.tensor(
                candidates, dtype=torch.long)[offsets]

        return iter(indices[self.rank:self.total_size:self.world_size].tolist())

    def __len__(self) -> int:
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
