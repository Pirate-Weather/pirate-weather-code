import numpy as np
import zarr

from API.ingest_utils import VALID_DATA_MAX, stack_process_tiles


def test_stack_process_tiles_joins_history_and_masks(tmp_path):
    """The stack feeds the final store directly, with no copy on disk to inspect.

    Protects what the ingests rely on: a variable's history stores and forecast
    are joined in time order, out-of-range values become NaN, and an exempt
    variable (GFS storm distance, CIN) keeps its values.
    """
    process_chunk = 4
    history = np.arange(2 * 6 * 10, dtype="float64").reshape(2, 6, 10)
    forecast = np.arange(3 * 6 * 10, dtype="float32").reshape(3, 6, 10) + 1000
    forecast[1, 2, 3] = VALID_DATA_MAX * 2
    arrays = []
    for index, values in enumerate((history, forecast)):
        array = zarr.create_array(
            tmp_path / f"{index}.zarr",
            shape=values.shape,
            chunks=(values.shape[0], process_chunk, process_chunk),
            dtype=values.dtype,
        )
        array[:] = values
        arrays.append(array)

    stacked = stack_process_tiles(
        [arrays, arrays], process_chunk, unmasked_variables=[1]
    )

    assert stacked.chunks[0] == (1, 1) and stacked.chunks[1] == (5,)
    result = stacked.compute()
    expected = np.concatenate([history, forecast]).astype("float32")
    np.testing.assert_array_equal(result[1], expected)
    expected[3, 2, 3] = np.nan
    np.testing.assert_array_equal(result[0], expected)
