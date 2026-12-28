"""Publishing a finished ingest run to the remote (a local directory here)."""

import json
import time

import numpy as np
import pandas as pd
import pytest
import zarr

from API import ingest_utils
from API.ingest_utils import open_remote, publish_ingest_run, read_published_run_time


def _write_run(process_dir, value):
    zarr_array = zarr.create_array(
        zarr.storage.LocalStore(process_dir / "GEFS.zarr"),
        shape=(2, 4, 4),
        chunks=(2, 2, 2),
        dtype="float32",
        overwrite=True,
    )
    zarr_array[:] = value


def test_second_publish_points_at_new_version_and_run_time(tmp_path, monkeypatch):
    """Every ingest publishes through this helper. A newer run must become a
    new version that the ``<MODEL>.current.json`` pointer names, with the
    previous version still in place (a sync may be copying it), and the pickle
    must carry the newer run time. Within a version the root ``zarr.json`` must
    be uploaded after the chunks and the pointer only after the whole store:
    the sync trusts the pointer to name a complete store, so moving it earlier
    could copy a half-uploaded one.
    """
    remote = open_remote(str(tmp_path / "Prod" / "v31"), "Download")
    upload_groups = []
    put_files = ingest_utils._put_files

    def recording_put_files(remote, uploads):
        upload_groups.append([key for _, key in uploads])
        put_files(remote, uploads)

    monkeypatch.setattr(ingest_utils, "_put_files", recording_put_files)

    first_run = pd.Timestamp("2026-10-19 06:00")
    second_run = pd.Timestamp("2026-10-19 12:00")
    versions = []
    for run_time, value in ((first_run, 1.0), (second_run, 2.0)):
        process_dir = tmp_path / f"process_{run_time.hour}"
        _write_run(process_dir, value)
        publish_ingest_run(
            ["GEFS.zarr"],
            run_time,
            "GEFS.time.pickle",
            process_dir=str(process_dir),
            remote=remote,
        )
        pointer = json.loads(
            (tmp_path / "Prod" / "v31" / "GEFS.current.json").read_text()
        )
        versions.append(pointer["store"])
        time.sleep(1.1)  # versions are stamped to the second

    assert versions[0] != versions[1]
    assert pointer["run_time"] == str(second_run)
    published = zarr.open_array(
        zarr.storage.LocalStore(tmp_path / "Prod" / "v31" / versions[1]), mode="r"
    )
    np.testing.assert_array_equal(published[:], np.full((2, 4, 4), 2.0, "float32"))
    assert (tmp_path / "Prod" / "v31" / versions[0] / "zarr.json").exists()
    assert read_published_run_time(remote, "GEFS.time.pickle") == second_run
    chunks, array_metadata, root_metadata = upload_groups[-3:]
    assert len(chunks) == 4 and all("/c/" in key for key in chunks)
    assert array_metadata == []
    assert root_metadata == [f"{versions[1]}/zarr.json"]


def test_failed_cleanup_still_publishes_and_next_run_retries(tmp_path, monkeypatch):
    """Deleting old versions is cleanup after the new version is live. When
    object storage won't answer the deletes (as OVH did for bulk deletes on
    2026-12-19 and 12-20), the run must still move the pointer and record its
    run time, and the next publish must remove the leftover versions, deleting
    their root ``zarr.json`` last so a half-deleted version is still found. With
    several left over, it must stop at the first failure: at up to 9 minutes each,
    they could outlast the job before the run time was recorded. One that can never
    be deleted must not keep the later ones, which are several GB each.
    """
    import obstore

    monkeypatch.setattr(ingest_utils, "CLEANUP_RETRY_SECONDS", 0)
    remote = open_remote(str(tmp_path / "Prod" / "v31"), "Download")
    root = tmp_path / "Prod" / "v31"
    real_delete = obstore.delete
    deletes = []

    def failing_delete(remote, keys):
        # A bulk delete can remove part of a batch and still fail: delete all but
        # the first key, then report an error, as obstore does for per-key failures.
        deletes.append(list(keys))
        for key in list(keys)[1:]:
            real_delete(remote, key)
        raise obstore.exceptions.GenericError("error sending request")

    def recording_delete(remote, keys):
        deletes.append(list(keys))
        real_delete(remote, keys)

    versions = []
    runs = [pd.Timestamp(f"2026-10-19 {hour:02d}:00") for hour in (0, 5, 10, 15, 20)]
    for index, run_time in enumerate(runs):
        # The third publish is the first with a version to delete. Fail it and the
        # next, which has two.
        failing = index in (2, 3)
        monkeypatch.setattr(
            obstore, "delete", failing_delete if failing else recording_delete
        )
        deletes.clear()
        process_dir = tmp_path / f"process_{index}"
        _write_run(process_dir, float(index))
        publish_ingest_run(
            ["GEFS.zarr"],
            run_time,
            "GEFS.time.pickle",
            process_dir=str(process_dir),
            remote=remote,
        )
        versions.append(json.loads((root / "GEFS.current.json").read_text())["store"])
        assert read_published_run_time(remote, "GEFS.time.pickle") == run_time
        if failing:
            # Cleanup failed part-way: chunks may be gone, but the root metadata
            # stays so the next publish still finds the version. The run is published.
            assert (root / versions[0] / "zarr.json").exists()
            tried = {key.split("/")[1] for batch in deletes for key in batch}
            assert len(tried) == 1
        time.sleep(1.1)  # versions are stamped to the second

    # The fifth publish deleted all three older versions, the leftovers included.
    for old in versions[:3]:
        assert not (root / old / "zarr.json").exists()
    assert (root / versions[3] / "zarr.json").exists()
    for old in versions[:3]:
        # The root metadata goes alone, in the last delete for that version.
        batches = [batch for batch in deletes if batch[0].startswith(old)]
        assert batches and batches[-1] == [f"{old}/zarr.json"]
        assert all(f"{old}/zarr.json" not in batch for batch in batches[:-1])

    # The oldest version can't be deleted, however often it is tried
    stuck, later = "GEFS/20261001T000000Z.zarr", "GEFS/20261002T000000Z.zarr"
    for old in (stuck, later):
        (root / old).mkdir()
        (root / old / "zarr.json").write_text("{}")

    def stuck_delete(remote, keys):
        if any(key.startswith(stuck) for key in keys):
            raise obstore.exceptions.PermissionDeniedError("object is locked")
        real_delete(remote, keys)

    monkeypatch.setattr(obstore, "delete", stuck_delete)
    ingest_utils.delete_old_versions(remote, "GEFS")
    assert (root / stuck / "zarr.json").exists()
    assert not (root / later / "zarr.json").exists()

    # A coding mistake is not slow storage: it must not be retried and logged as that
    def broken_delete(remote, keys):
        raise TypeError("Expected string path")

    (root / versions[0]).mkdir(parents=True, exist_ok=True)
    (root / versions[0] / "zarr.json").write_text("{}")
    monkeypatch.setattr(obstore, "delete", broken_delete)
    with pytest.raises(TypeError):
        ingest_utils.delete_old_versions(remote, "GEFS")
