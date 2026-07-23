import torch
from torch.utils.data import Dataset

from uav_routing.data.schemas import SequenceSample


class SequenceDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, samples: list[SequenceSample]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[index]
        x = torch.tensor(sample.features, dtype=torch.float32)
        y = torch.tensor([sample.label], dtype=torch.float32)
        return x, y
