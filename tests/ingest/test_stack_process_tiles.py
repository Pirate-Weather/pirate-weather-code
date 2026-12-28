import numpy as np
import pytest
import zarr

from API.ingest_utils import VALID_DATA_MAX, stack_process_tiles


def test_stack_process_tiles_joins_history_and_masks(tmp_path):
    """The stack feeds the final store directly, with no copy on disk to inspect.

    Protects what the ingests rely on: a variable's history stores and forecast
    are joined in time order, out-of-range values become NaN, and an exempt
    variable (GFS storm distance, CIN) keeps its values. A part on another grid was
    cropped to the first one's, which would put its values in the wrong place, so it
    must fail the run.
    """
    process_chunk = 4
    history = np.arange(2 * 6 * 10, dtype="float64").reshape(2, 6, 10)
    forecast = np.arange(3 * 6 * 10, dtype="float32").reshape(3, 6, 10) + 1000
    forecast[1, 2, 3] = VALID_DATA_MAX * 2
    # Different values per variable, so reading the wrong one shows
    sources = [(history, forecast), (history + 5000, forecast + 5000)]
    variable_arrays = []
    for var_index, parts in enumerate(sources):
        arrays = []
        for part_index, values in enumerate(parts):
            array = zarr.create_array(
                tmp_path / f"{var_index}_{part_index}.zarr",
                shape=values.shape,
                chunks=(values.shape[0], process_chunk, process_chunk),
                dtype=values.dtype,
            )
            array[:] = values
            arrays.append(array)
        variable_arrays.append(arrays)

    stacked = stack_process_tiles(
        variable_arrays, process_chunk, unmasked_variables=[1]
    )

    assert stacked.chunks[0] == (1, 1) and stacked.chunks[1] == (5,)
    result = stacked.compute()
    masked, unmasked = (np.concatenate(parts).astype("float32") for parts in sources)
    masked[3, 2, 3] = np.nan
    np.testing.assert_array_equal(result[0], masked)
    np.testing.assert_array_equal(result[1], unmasked)

    other_grid = zarr.create_array(
        tmp_path / "other_grid.zarr", shape=(3, 7, 10), chunks=(3, 4, 4), dtype="f4"
    )
    variable_arrays[1][1] = other_grid
    with pytest.raises(ValueError, match=r"Variable 1 holds shapes \[\(3, 7, 10\)\]"):
        stack_process_tiles(variable_arrays, process_chunk)
