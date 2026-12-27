# SPDX-License-Identifier: GPL-3.0-only
from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetSplit:
    train: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]

    def __post_init__(self) -> None:
        identifiers = self.train + self.validation + self.test
        if not self.train or not self.validation or not self.test:
            raise ValueError("each split must contain at least one group")
        if any(not value.strip() for value in identifiers):
            raise ValueError("group identifiers must not be empty")
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("group identifiers must be unique across splits")
