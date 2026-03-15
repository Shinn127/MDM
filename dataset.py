import os
import random
import codecs as cs
from os.path import join as pjoin

import numpy as np
import torch
from torch.utils import data
from tqdm import tqdm


class TextMotionGenerationDataset(data.Dataset):
    """Text-to-motion generation dataset for the 272-dim HumanML3D representation."""

    def __init__(
        self,
        dataset_name,
        split="train",
        min_seq_length=30,
        max_motion_length=196,
        unit_length=4,
    ):
        self.dataset_name = dataset_name
        self.split = split
        self.min_seq_length = min_seq_length
        self.max_motion_length = max_motion_length
        self.unit_length = unit_length
        self._max_motion_seq_length = 0

        if dataset_name == "t2m_272":
            self.data_root = "./humanml3d_272"
            self.motion_dir = pjoin(self.data_root, "motion_data")
            self.text_dir = pjoin(self.data_root, "texts")
            self.meta_dir = pjoin(self.data_root, "mean_std")
            split_file = pjoin(self.data_root, "split", f"{split}.txt")
        else:
            raise ValueError(f"Dataset {dataset_name} not supported. Only 't2m_272' is available.")

        self.mean = np.load(pjoin(self.meta_dir, "Mean.npy"))
        self.std = np.load(pjoin(self.meta_dir, "Std.npy"))

        with cs.open(split_file, "r", encoding="utf-8") as file_obj:
            id_list = [line.strip() for line in file_obj.readlines()]

        self.samples = []
        for name in tqdm(id_list, desc=f"Loading {split} generation samples"):
            motion_path = pjoin(self.motion_dir, name + ".npy")
            text_path = pjoin(self.text_dir, name + ".txt")
            if not (os.path.exists(motion_path) and os.path.exists(text_path)):
                continue

            try:
                full_motion = np.load(motion_path)
                seq_len = full_motion.shape[0]
            except Exception:
                continue

            if seq_len < self.min_seq_length:
                continue
            self._max_motion_seq_length = max(self._max_motion_seq_length, seq_len)

            with cs.open(text_path, "r", encoding="utf-8") as file_obj:
                lines = file_obj.readlines()

            for line in lines:
                line = line.strip()
                if not line:
                    continue

                parts = line.split("#")
                if len(parts) < 4:
                    continue

                caption = parts[0]
                try:
                    from_tag = float(parts[2]) if parts[2].strip() != "" else 0.0
                    to_tag = float(parts[3]) if parts[3].strip() != "" else 0.0
                except ValueError:
                    continue

                if np.isnan(from_tag):
                    from_tag = 0.0
                if np.isnan(to_tag):
                    to_tag = 0.0

                if from_tag == 0.0 and to_tag == 0.0:
                    self.samples.append(
                        {
                            "motion_path": motion_path,
                            "caption": caption,
                        }
                    )

        print(
            f"✅ Loaded {len(self.samples)} generation samples from {len(id_list)} IDs "
            f"(min length >= {min_seq_length})."
        )

    def get_max_motion_seq_length(self):
        return self._max_motion_seq_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        motion = np.load(sample["motion_path"])
        caption = sample["caption"]

        seq_len = motion.shape[0]
        if seq_len > self.max_motion_length:
            if random.random() < 2.0 / 3.0:
                target_len = self.max_motion_length
            else:
                target_len = self.max_motion_length - self.unit_length
            start = random.randint(0, seq_len - target_len)
            motion_seq = motion[start:start + target_len]
        else:
            target_len = seq_len
            motion_seq = motion

        motion_seq = (motion_seq - self.mean) / self.std

        if target_len < self.max_motion_length:
            pad_len = self.max_motion_length - target_len
            pad = np.zeros((pad_len, motion_seq.shape[1]), dtype=motion_seq.dtype)
            motion_seq = np.concatenate([motion_seq, pad], axis=0)

        return caption, motion_seq.astype(np.float32)


def DATALoaderGeneration(
    dataset_name,
    batch_size,
    num_workers=8,
    split="train",
    min_seq_length=30,
    max_motion_length=196,
    unit_length=4,
):
    dataset = TextMotionGenerationDataset(
        dataset_name=dataset_name,
        split=split,
        min_seq_length=min_seq_length,
        max_motion_length=max_motion_length,
        unit_length=unit_length,
    )

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
        collate_fn=lambda batch: (
            [item[0] for item in batch],
            torch.stack([torch.from_numpy(item[1]) for item in batch], dim=0),
        ),
    )


__all__ = [
    "TextMotionGenerationDataset",
    "DATALoaderGeneration",
]
