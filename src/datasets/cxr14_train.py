"""run.py dataset "cxr14": the ChestX-ray14 corpus (datasets/cxr14.py) as a finetune-diffusion
training corpus, the chest X-ray counterpart of the "git10m" wrapper (datasets/git10m.py).

Kept out of datasets/cxr14.py so that `python -m datasets.cxr14 ...` (convert, build-index,
check) does not register a dataset twice. The train / measurement / val views follow the git10m
wrapper: the retained bucket trains; the measurement batches come from the same rows (there is no
flip to switch off); the validation bucket, whose patients never train, is the val set and the
FID reference. Resume positions the same seeded permutation sampler as git10m.
"""

from __future__ import annotations

import torch
from registry import register_dataset
from torch.utils.data import DataLoader
from utils import seed_worker

from .cxr14 import Cxr14Dataset
from .git10m import PermutationSampler
from .utils import _strided_indices


@register_dataset("cxr14")
class Cxr14Wrapper:
    def __init__(self, cfg) -> None:
        c = cfg.cxr14
        # finetune-diffusion trains on it; gen-eval reads only the val view (validation-bucket patients,
        # never trained on) as the FID reference (design 8.5)
        if cfg.task not in ("finetune-diffusion", "gen-eval"):
            raise ValueError(
                f"dataset cxr14 is a training corpus for task='finetune-diffusion' (or the gen-eval "
                f"reference), got {cfg.task!r}"
            )
        if not c.index:
            raise ValueError(
                "dataset cxr14 needs --cxr14.index <index npz> (python -m datasets.cxr14 build-index)"
            )
        if cfg.label_fraction != 1.0:
            raise ValueError("cxr14 trains label-free; run with label_fraction=1.0")
        img_size = cfg.img_size[0] if isinstance(cfg.img_size, list) else int(cfg.img_size)
        if img_size % 32:
            raise ValueError(
                f"img_size {img_size}: must be a multiple of 32 (VAE /8, 2x2 packing, teacher grids)"
            )
        kw = dict(
            arrow_dir=cfg.dataset.path,
            index_npz=c.index,
            img_size=img_size,
            # a smoke index (partial shards) only with --max-samples, as for git10m's shard subset
            allow_smoke=cfg.max_samples is not None,
            manifest_dir=c.manifest_dir or None,
        )
        self.category_list: list[str] = []
        self.train_full = Cxr14Dataset(which="train", **kw)
        self.meas_src = self.train_full  # no augmentation, so the measurement source is the train view
        self.val_full = Cxr14Dataset(which="val", **kw)  # validation-bucket patients: never trained on
        self.describe = self.train_full.describe()
        self.train = self.train_full
        if cfg.max_samples is not None:
            self.train = torch.utils.data.Subset(
                self.train_full, _strided_indices(len(self.train_full), cfg.max_samples)
            )
        self.batch_size = int(cfg.batch_size)
        if len(self.train) < self.batch_size:
            raise ValueError(f"train set {len(self.train)} < batch size {self.batch_size}")

    def train_loader(self, cfg, consumed_microbatches: int = 0) -> DataLoader:
        """Seeded permutation per pass, positioned at the microbatch the run has consumed (resume)."""
        bpe = len(self.train) // self.batch_size
        sampler = PermutationSampler(
            len(self.train),
            cfg.seed,
            epoch=consumed_microbatches // bpe,
            pos=(consumed_microbatches % bpe) * self.batch_size,
        )
        return DataLoader(
            self.train,
            batch_size=self.batch_size,
            sampler=sampler,
            num_workers=cfg.num_workers,
            pin_memory=True,
            worker_init_fn=seed_worker,
            drop_last=True,
        )

    def get_data(self, cfg) -> dict:
        val = DataLoader(
            self.val_full,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=True,
        )
        return {"train": self.train_loader(cfg, 0), "val": val}
