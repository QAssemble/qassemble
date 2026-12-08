import numpy as np
import pytest

from QAssemble.utility.MPIManager import Node
from QAssemble.utility.StagedHDF5 import load_saved_dataset, save_distributed_dataset


GRID = (2, 3, 4)


def test_serial_node_round_trip():
    node = Node(GRID)
    vector = np.arange(node.nk, dtype=np.complex128)

    assert node.parallel is False
    for space in ("k", "r"):
        np.testing.assert_array_equal(node.from_box(node.to_box(vector, space)), vector)


def test_serial_node_passes_inputs_through():
    node = Node(GRID)
    vector = np.arange(node.nk, dtype=np.complex128)
    box = vector.reshape(GRID, order="F")

    for space in ("k", "r"):
        np.testing.assert_array_equal(node.to_box(vector, space), vector)
    np.testing.assert_array_equal(node.from_box(box), box)


def test_serial_node_global_indices_are_x_fastest():
    node = Node(GRID)
    coords = np.indices(GRID).reshape(3, -1, order="F")
    expected = np.ravel_multi_index(coords, GRID, order="F")

    for indices in (node.klocal, node.rlocal, node.kglob[0], node.rglob[0]):
        np.testing.assert_array_equal(indices, expected)


@pytest.mark.parametrize(
    "use_serial_node",
    [
        pytest.param(False, id="no-node"),
        pytest.param(
            True, id="serial-node",
            marks=pytest.mark.xfail(strict=True, reason="stage 3", raises=AttributeError),
        ),
    ],
)
def test_staged_hdf5_round_trip(tmp_path, use_serial_node):
    node = Node(GRID) if use_serial_node else None
    data = np.array([[1 + 2j, -3j], [-4 + 1j, 2 - 5j]])
    location = {
        "hdf5file": str(tmp_path / "roundtrip.h5"),
        "group": "gw",
        "subgroup": "G",
        "dataset_name": "field",
    }

    save_distributed_dataset(**location, data=data, nodedict=node)
    np.testing.assert_array_equal(load_saved_dataset(**location), data)
