import os
import sys
import pytest

from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from dataset_classes.h5_datasets.h5_dataset import H5Dataset


test_file_dir = "tests/data_loading/test_files"

@pytest.mark.parametrize(
    "h5_file_name, expected_length",
    [
        ("simple_data_discrete.h5", 5),
        ("simple_data_continuous.h5", 5),
        ("simple_data_continuous_w_NaN.h5", 5),
    ]
)
def test_dataset_length(h5_file_name: str, expected_length: int):
    dataset = H5Dataset(
        file_path=os.path.join(test_file_dir, h5_file_name),
    )
    assert len(dataset) == expected_length
