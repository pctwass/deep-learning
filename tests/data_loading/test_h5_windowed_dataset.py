import os
import sys
import pytest
import numpy as np

from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from dataset_classes.h5_datasets.wnd_h5_dataset import WindowedH5Dataset
from dataset_classes.dataset_enums import LabelType


test_file_dir = "tests/data_loading/test_files"


@pytest.mark.parametrize(
    "h5_file_name, expected_length",
    [
        ("windowd_float_data.h5", 3),
        ("windowd_float_data_2D.h5", 3),
        ("windowd_float_data_overlap.h5", 4),
        ("windowd_float_data_gaps.h5", 3),
    ]
)
def test_windowed_dataset_length(h5_file_name: str, expected_length: int):
    dataset = WindowedH5Dataset(
        file_path=os.path.join(test_file_dir, h5_file_name),
    )
    assert len(dataset) == expected_length


@pytest.mark.parametrize(
    "h5_file_name, expected_features",
    [
        ("windowd_float_data.h5", [[1.1,2.2],[4.4,5.5],[7.7,8.8]]),
        ("windowd_float_data_2D.h5", [[[1.1,1.2],[2.1,2.2]],[[4.1,4.2],[5.1,5.2]],[[7.1,7.2],[8.1,8.2]]]),
        ("windowd_float_data_overlap.h5", [[1.1,2.2,3.3,4.4],[3.3,4.4,5.5,6.6],[4.4,5.5,6.6,7.7],[5.5,6.6,7.7,8.8]]),
        ("windowd_float_data_gaps.h5", [[2.2,3.3],[5.5,6.6],[9.9,11.0]]),
    ]
)
def test_windowed_dataset_features(h5_file_name: str, expected_features: np.ndarray):
    dataset = WindowedH5Dataset(
        file_path=os.path.join(test_file_dir, h5_file_name),
    )
    actual_features = dataset[:][0]
    actual_features = actual_features.numpy()
    expected_features = np.array(expected_features, dtype=np.float32)
    assert np.array_equal(actual_features, expected_features, equal_nan=True)


@pytest.mark.parametrize(
    "h5_file_name, expected_features",
    [
        ("windowd_float_data.h5", [[1.1,2.2,3.3],[4.4,5.5,6.6],[7.7,8.8,9.9]]),
        ("windowd_float_data_2D.h5", [[[1.1,1.2],[2.1,2.2],[3.1,3.2]],[[4.1,4.2],[5.1,5.2],[6.1,6.2]],[[7.1,7.2],[8.1,8.2],[9.1,9.2]]]),
        ("windowd_float_data_overlap.h5", [[1.1,2.2,3.3,4.4,5.5],[3.3,4.4,5.5,6.6,7.7],[4.4,5.5,6.6,7.7,8.8],[5.5,6.6,7.7,8.8,9.9]]),
        ("windowd_float_data_gaps.h5", [[2.2,3.3,4.4],[5.5,6.6,7.7],[9.9,11.0,12.1]]),
    ]
)
def test_windowed_dataset_features_include_window_end(h5_file_name: str, expected_features: np.ndarray):
    dataset = WindowedH5Dataset(
        file_path=os.path.join(test_file_dir, h5_file_name),
        do_include_window_end_stamp=True,
    )
    actual_features = dataset[:][0]
    actual_features = actual_features.numpy()
    expected_features = np.array(expected_features, dtype=np.float32)
    assert np.array_equal(actual_features, expected_features, equal_nan=True)


@pytest.mark.parametrize(
    "h5_file_name, expected_labels",
    [
        ("windowd_float_data.h5", [1,2,3]),
        ("windowd_float_data_overlap.h5", [1,2,3,4]),
        ("windowd_float_data_gaps.h5", [1,2,3]),
    ]
)
def test_windowed_dataset_labels(h5_file_name: str, expected_labels: list):
    dataset = WindowedH5Dataset(
        file_path=os.path.join(test_file_dir, h5_file_name), label_type=LabelType.Discrete,
    )
    actual_labels = list(dataset[:][1])
    assert actual_labels == expected_labels


@pytest.mark.parametrize(
    "h5_file_name, idx, expected_features, expected_label, do_include_window_end_stamp",
    [
        ("windowd_float_data.h5", 0, [1.1,2.2], 1, False),
        ("windowd_float_data.h5", 0, [1.1,2.2,3.3], 1, True),
        ("windowd_float_data.h5", -1, [7.7,8.8], 3, False),
        ("windowd_float_data_2D.h5", 0, [[1.1,1.2],[2.1,2.2]], 1, False),
        ("windowd_float_data_2D.h5", 0, [[1.1,1.2],[2.1,2.2],[3.1,3.2]], 1, True),
        ("windowd_float_data_overlap.h5", 1, [3.3,4.4,5.5,6.6], 2, False),
        ("windowd_float_data_gaps.h5", 2, [9.9,11.0], 3, False),
    ]
)
def test_windowed_dataset_random_access(h5_file_name: str, idx: int, expected_features: np.ndarray,  expected_label: any, do_include_window_end_stamp: bool):
    dataset = WindowedH5Dataset(
        file_path=os.path.join(test_file_dir, h5_file_name), label_type=LabelType.Discrete,
        do_include_window_end_stamp=do_include_window_end_stamp
    )
    actual_features, actual_label = dataset[idx]
    assert actual_label == expected_label

    actual_features = actual_features.numpy()
    expected_features = np.array(expected_features, dtype=np.float32)
    assert np.array_equal(actual_features, expected_features)


@pytest.mark.parametrize(
    "h5_file_name, expected_features",
    [
        ("simple_float_data.h5", [[1.1], [2.2], [3.3], [4.4], [5.5]]),
    ]
)
def test_windowed_dataset_no_single_window_squeeze(h5_file_name: str, expected_features: np.ndarray):
    dataset = WindowedH5Dataset(
        file_path=os.path.join(test_file_dir, h5_file_name),
        do_squeeze_single_sample_window=False
    )
    actual_features = dataset[:][0]
    actual_features = actual_features.numpy()
    expected_features = np.array(expected_features, dtype=np.float32)
    assert np.array_equal(actual_features, expected_features, equal_nan=True)


@pytest.mark.parametrize(
    "h5_file_name, feature_key, timestamps_key, windows_key, label_key, expected_features, expected_labels, label_type",
    [
        ("simple_float_data_alt_keys.h5", "x", "t", "w", "y", [1.1, 2.2, 3.3, 4.4, 5.5], [1,2,3,4,5], LabelType.Discrete),
    ]
)
def test_windowed_dataset_alt_keys(h5_file_name: str, feature_key: str, timestamps_key: str, windows_key: str, label_key: str, expected_features: np.ndarray, expected_labels: list, label_type: LabelType):
    dataset = WindowedH5Dataset(
        file_path=os.path.join(test_file_dir, h5_file_name), 
        data_keys=feature_key, timestamps_key=timestamps_key, windows_key=windows_key, label_key=label_key,
        label_type=label_type,
    )
    actual_features, actual_labels = dataset[:]

    actual_labels = list(actual_labels)
    assert actual_labels == expected_labels

    actual_features = actual_features.numpy()
    expected_features = np.array(expected_features, dtype=np.float32)
    assert np.array_equal(actual_features, expected_features)


# ================================
# --- inherited dataset tests ----
# ================================
@pytest.mark.parametrize(
    "h5_file_name, expected_length",
    [
        ("simple_int_data.h5", 5),
        ("simple_float_data.h5", 5),
        ("simple_float_data_w_NaN.h5", 5),
        ("simple_float_data_2D.h5", 3),
        ("simple_float_data_3D.h5", 3),
    ]
)
def test_dataset_length(h5_file_name: str, expected_length: int):
    dataset = WindowedH5Dataset(
        file_path=os.path.join(test_file_dir, h5_file_name),
    )
    assert len(dataset) == expected_length


@pytest.mark.parametrize(
    "h5_file_name, expected_features",
    [
        ("simple_int_data.h5", [1, 2, 3, 4, 5]),
        ("simple_float_data.h5", [1.1, 2.2, 3.3, 4.4, 5.5]),
        ("simple_float_data_w_NaN.h5", [1.1, 2.2, np.nan, 3.3, np.nan]),
        ("simple_float_data_2D.h5", [[1.1,1.2,1.3],[2.1,2.2,2.3],[3.1,3.2,3.3]]),
        ("simple_float_data_3D.h5", [[[1.11,1.12],[1.21,1.22]],[[2.11,2.12],[2.21,2.22]],[[3.11,3.12],[3.21,3.22]]]),
    ]
)
def test_dataset_features(h5_file_name: str, expected_features: np.ndarray):
    dataset = WindowedH5Dataset(
        file_path=os.path.join(test_file_dir, h5_file_name),
    )
    actual_features = dataset[:][0]
    actual_features = actual_features.numpy()
    expected_features = np.array(expected_features, dtype=np.float32)
    assert np.array_equal(actual_features, expected_features, equal_nan=True)


@pytest.mark.parametrize(
    "h5_file_name, expected_labels, label_type",
    [
        ("simple_float_data.h5", [1,2,3,4,5], LabelType.Discrete),
        ("simple_float_data.h5", [1,2,3,4,5], LabelType.Continuous),
        ("simple_float_data_float_labels.h5", [1.1,2.2,3.3,4.4,5.5], LabelType.Continuous),
        ("simple_float_data_string_labels.h5", [b"a",b"b",b"c",b"d",b"e"], LabelType.Discrete),
    ]
)
def test_dataset_labels(h5_file_name: str, expected_labels: list, label_type: LabelType):
    dataset = WindowedH5Dataset(
        file_path=os.path.join(test_file_dir, h5_file_name), label_type=label_type,
    )
    actual_labels = list(dataset[:][1])
    assert actual_labels == expected_labels


@pytest.mark.parametrize(
    "h5_file_name, idx, expected_features, expected_label, label_type",
    [
        ("simple_float_data.h5", 0, 1.1, 1, LabelType.Discrete),
        ("simple_float_data_float_labels.h5", 3, 4.4, 4.4, LabelType.Continuous),
        ("simple_float_data_string_labels.h5", -1, 5.5, b"e", LabelType.Discrete),
        ("simple_float_data_2D.h5", 1, [2.1,2.2,2.3], 2, LabelType.Discrete),
        ("simple_float_data_3D.h5", 0, [[1.11,1.12],[1.21,1.22]], 1, LabelType.Discrete),
    ]
)
def test_dataset_random_access(h5_file_name: str, idx: int, expected_features: np.ndarray,  expected_label: any, label_type: LabelType):
    dataset = WindowedH5Dataset(
        file_path=os.path.join(test_file_dir, h5_file_name), label_type=label_type,
    )
    actual_features, actual_label = dataset[idx]
    assert actual_label == expected_label

    actual_features = actual_features.numpy()
    expected_features = np.array(expected_features, dtype=np.float32)
    assert np.array_equal(actual_features, expected_features)


@pytest.mark.parametrize(
    "h5_file_name, idx, label_map, expected_labels",
    [
        ("simple_float_data.h5", 0, {1:11, 2:12, 3:13, 4:14, 5:15}, 11),
        ("simple_float_data.h5", 0, {1:'a', 2:'b', 3:'c', 4:'d', 5:'e'}, 'a'),
        ("simple_float_data.h5", 0, {2:'b', 3:'c', 4:'d', 5:'e'}, 1),
    ]
)
def test_dataset_label_map_single_label(h5_file_name: str, idx: int, label_map: dict, expected_labels: any):
    dataset = WindowedH5Dataset(
        file_path=os.path.join(test_file_dir, h5_file_name), 
        label_map=label_map, label_type=LabelType.Discrete,
    )
    actual_labels = dataset[idx][1]
    assert actual_labels == expected_labels


@pytest.mark.parametrize(
    "h5_file_name, label_map, expected_labels",
    [
        ("simple_float_data.h5", {1:11, 2:12, 3:13, 4:14, 5:15}, [11,12,13,14,15]),
        ("simple_float_data.h5", {1:'a', 2:'b', 3:'c', 4:'d', 5:'e'}, ['a','b','c','d','e']),
        ("simple_float_data.h5", {1:'a', 2:'a', 3:'a', 4:'b', 5:'b'}, ['a','a','a','b','b']),
        ("simple_float_data.h5", {1:11, 2:12, 3:13}, [11,12,13,4,5]),
        ("simple_float_data.h5", {1:11, 6:16}, [11,2,3,4,5]),
    ]
)
def test_dataset_label_map_all_labels(h5_file_name: str, label_map: dict, expected_labels: list):
    dataset = WindowedH5Dataset(
        file_path=os.path.join(test_file_dir, h5_file_name), 
        label_map=label_map, label_type=LabelType.Discrete,
    )
    actual_labels = list(dataset[:][1])
    assert actual_labels == expected_labels


@pytest.mark.parametrize(
    "h5_file_name, idx, expected_features, expected_labels",
    [
        ("simple_float_data_NaN_labels.h5", 0, 1.1, 1),
        ("simple_float_data_NaN_labels.h5", 2, 5.5, 5),
        ("simple_float_data_NaN_labels.h5", None, [1.1,2.2,5.5], [1,2,5]),
        ("simple_float_data.h5", None, [1.1,2.2,3.3,4.4,5.5], [1,2,3,4,5]),
    ]
)
def test_dataset_skip_bad_labels(h5_file_name: str, idx: int, expected_features: np.ndarray, expected_labels: any):
    dataset = WindowedH5Dataset(
        file_path=os.path.join(test_file_dir, h5_file_name),
        skip_bad_label_entries=True 
    )
    if idx is not None:
       actual_features, actual_labels = dataset[idx]
    else:
        actual_features, actual_labels = dataset[:]
        actual_labels = list(actual_labels)

    assert actual_labels == expected_labels
    
    actual_features = actual_features.numpy()
    expected_features = np.array(expected_features, dtype=np.float32)
    assert np.array_equal(actual_features, expected_features)
