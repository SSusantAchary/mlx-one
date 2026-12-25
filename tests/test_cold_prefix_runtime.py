"""Crash, corruption, private namespaces and owner adoption for the SSD tier."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file
from test_dense_batching import native as native

from mlx_one import Engine
from mlx_one.engine.cache import CacheBundle
from mlx_one.engine.cache_manager import CacheManager
from mlx_one.engine.cache_specs import CacheConfig, LayerStateSpec
from mlx_one.engine.cold_prefix import ColdPrefixStore, _digest, canonical_json
from mlx_one.engine.components import FullKVComponent
from mlx_one.text.loading import _artifact_stamps, _checkpoint_artifacts


def snapshot(length=4):
    component=FullKVComponent()
    tensors = np.arange(length * 2, dtype=np.float16).reshape(1, 1, length, 2)
    component.update(tensors, tensors + np.float16(1))
    return CacheBundle((component,))


@contextmanager
def owned(bundle):
    try:
        yield bundle
    finally:
        bundle.release()


def test_cold_generations_identity_trim_corruption_and_atomic_failure(native,tmp_path,monkeypatch):
    import mlx_one.engine.cold_prefix as cold

    manager=CacheManager(native)
    fp=manager.fingerprint(namespace='alice')
    store=ColdPrefixStore(tmp_path/'ssd',budget_bytes=1000000,staging_bytes=1000000)
    specs=(LayerStateSpec(0,'full_kv',1,2,2,'float16'),)
    donor=snapshot()
    try:
        assert store.put(fp,(1,2,3,4),donor,specs)
        assert store.preview(replace(fp,namespace='bob'),(1,2,3,5))==0
        assert store.preview(fp,(1,2,3,4))==3
        count,restored=store.lookup(fp,(1,2,3,5),specs)
        assert count==3 and restored.offset==3 and donor.offset==4
        restored.release()
        old=(store.root/'index.json').read_bytes()
        original=cold._atomic_json
        monkeypatch.setattr(cold,'_atomic_json',lambda *a,**kw:(_ for _ in ()).throw(
            OSError('commit injection')))
        with pytest.raises(OSError,match='injection'):
            store.put(fp,(5,6,7,8),donor,specs)
        assert (store.root/'index.json').read_bytes()==old
        assert store.preview(fp,(1,2,3,4))==3
        monkeypatch.setattr(cold,'_atomic_json',original)
        assert len([p for p in store.root.iterdir() if p.is_dir()])==1
        payload=next(store.root.glob('*/*.safetensors'))
        data=payload.read_bytes()
        payload.write_bytes(data[:-1]+bytes([data[-1]^1]))
        assert store.lookup(fp,(1,2,3,5),specs) is None
        assert store.rejections == 1
        assert donor.offset==4
    finally:
        donor.release()
        manager.close()


def test_cold_capacity_cancellation_and_full_state_boundary(native,tmp_path):
    manager=CacheManager(native)
    fp=manager.fingerprint(namespace='principal')
    donor=snapshot()
    store=ColdPrefixStore(tmp_path/'ssd',budget_bytes=1000000,staging_bytes=10)
    try:
        specs=(LayerStateSpec(0,'full_kv',1,2,2,'float16'),)
        assert not store.put(fp,(1,2,3,4),donor,specs)
        assert not store.put(fp,(1,2,3,4),donor,specs,cancelled=lambda:True)
        assert store.stats()['entries']==0
        assert not store.put(replace(fp,multimodal_identity='image'),(1,2,3,4),donor,specs)
    finally:
        donor.release()
        manager.close()


def test_opt_in_manager_restores_from_disk_after_ram_clear(native,tmp_path):
    manager=CacheManager(native,CacheConfig(ssd_cache_directory=str(tmp_path/'ssd'),
        ssd_cache_budget_bytes=1000000,ssd_staging_budget_bytes=1000000))
    fp=manager.fingerprint(namespace='alice')
    donor=manager.create_handle('donor')
    borrower=manager.create_handle('borrower')
    try:
        for cache in donor.bundle.entries:
            cache.update(np.ones((1,1,4,2),np.float16),np.ones((1,1,4,2),np.float16))
        assert manager.publish_prefix(donor,fp,(1,2,3,4))
        manager.clear_prefixes()
        assert manager.preview_prefix(fp,(1,2,3,5))==3
        assert manager.adopt_prefix(borrower,fp,(1,2,3,5))==3
        assert borrower.metadata['prefix_storage_tier']=='ssd'
        assert donor.bundle.offset==4 and borrower.bundle.offset==3
        assert manager.stats().reserved_bytes==0
        manager.release(donor)
        assert borrower.bundle.offset==3
    finally:
        manager.close()
    assert manager.stats().active_handles==0


def test_quota_eviction_and_no_unrelated_directory_adoption(native,tmp_path):
    store=ColdPrefixStore(tmp_path/'ssd',budget_bytes=1000000,max_entries=1,staging_bytes=1000000)
    manager=CacheManager(native)
    donor=snapshot()
    fp=manager.fingerprint(namespace='alice')
    specs=(LayerStateSpec(0,'full_kv',1,2,2,'float16'),)
    try:
        assert store.put(fp,(1,2,3,4),donor,specs)
        assert store.put(fp,(5,6,7,8),donor,specs)
        assert store.stats()['entries']==1
        assert store.preview(fp,(1,2,3,4))==0
        assert len(list(store.root.glob('*/*.safetensors')))==1
        unrelated=tmp_path/'assets'
        unrelated.mkdir()
        (unrelated/'weights.txt').write_text('keep')
        other = ColdPrefixStore(unrelated, budget_bytes=1_000_000)
        assert other.preview(fp, (1, 2)) == 0
        with pytest.raises(ValueError, match="dedicated"):
            other.put(fp, (1, 2, 3, 4), donor, specs)
        assert (unrelated/'weights.txt').read_text()=='keep'
    finally:
        donor.release()
        manager.close()


@pytest.fixture
def cold_generation(native, tmp_path):
    manager = CacheManager(native)
    donor = snapshot()
    fingerprint = manager.fingerprint(namespace="principal")
    specs = (LayerStateSpec(0, "full_kv", 1, 2, 2, "float16"),)
    store = ColdPrefixStore(tmp_path / "ssd", budget_bytes=1_000_000, max_entries=3)
    assert store.put(fingerprint, (1, 2, 3, 4), donor, specs)
    try:
        yield store, fingerprint, donor, specs
    finally:
        donor.release()
        manager.close()


@pytest.mark.parametrize("change", ["checksum", "token_ids", "generation", "truncate"])
def test_corrupt_index_or_payload_fails_closed(cold_generation, change):
    store, fp, _, specs = cold_generation
    path = store.root / "index.json"
    index = json.loads(path.read_text())
    entry = index["entries"][0]
    query = (1, 2, 3, 4, 5)
    if change == "checksum":
        index["sha256"] = "0" * 64
    elif change == "token_ids":
        entry["tokens"] = [5, 6, 7, 8]
        query = (5, 6, 7, 8, 9)
    elif change == "generation":
        entry["generation"] = "../outside"
    else:
        payload = next((store.root / entry["generation"]).glob("*.safetensors"))
        payload.write_bytes(payload.read_bytes()[:-1])
    if change != "checksum":
        index["sha256"] = _digest(index["entries"])
    path.write_text(json.dumps(index))
    assert store.lookup(fp, query, specs) is None
    assert store.hits == 0


def test_cold_identity_cancel_and_lru_under_byte_quota(cold_generation):
    store, fp, donor, specs = cold_generation
    query = (1, 2, 3, 4, 5)
    for field in ("revision", "model_identity", "tokenizer_identity", "template_identity",
                  "rope_identity", "namespace", "topology_digest", "key_type"):
        assert store.lookup(replace(fp, **{field: "mismatch"}), query, specs) is None
    assert store.lookup(fp, (9, *query), specs) is None
    size = store.stats()["disk_bytes"]
    store.budget = size * 2
    assert store.put(fp, (5, 6, 7, 8), donor, specs)
    count, restored = store.lookup(fp, query, specs)
    assert count == 4
    restored.release()
    assert not store.put(fp, (11, 12, 13, 14), donor, specs,
                         cancelled=iter((False, True)).__next__)
    assert store.stats()["entries"] == 2
    assert store.put(fp, (11, 12, 13, 14), donor, specs)
    assert store.preview(fp, (5, 6, 7, 8, 9)) == 0
    assert store.preview(fp, query) == 4
    assert store.stats()["disk_bytes"] == store.budget
    assert len(list(store.root.glob("*/*.safetensors"))) == 2


def test_index_sync_failure_does_not_unlink_published_generation(cold_generation, monkeypatch):
    import mlx_one.engine.cold_prefix as cold

    store, fp, donor, specs = cold_generation

    sync = cold._sync_directory
    calls = 0

    def fail_sync(path):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("directory sync injection")
        sync(path)

    monkeypatch.setattr(cold, "_sync_directory", fail_sync)
    with pytest.raises(OSError, match="directory sync injection"):
        store.put(fp, (5, 6, 7, 8), donor, specs)
    count, restored = store.lookup(fp, (5, 6, 7, 8, 9), specs)
    assert count == 4
    restored.release()


def create_artifacts(root):
    root.mkdir()
    (root / "config.json").write_text('{"model_type":"qwen2"}')
    (root / "tokenizer.json").write_text('{"fixture":"tokenizer-a"}')
    save_file({"weights": np.ones(2, dtype=np.float16)}, root / "model.safetensors")


def loaded_fixture(bundle, root):
    tokenizer_artifacts = _artifact_stamps("tokenizer", (root / "tokenizer.json",))
    return replace(bundle, path=root,
                   cache_artifacts=(*_checkpoint_artifacts(root), *tokenizer_artifacts))


def persistent_config(path, **kwargs):
    return CacheConfig(ssd_cache_directory=str(path), ssd_cache_budget_bytes=1_000_000,
                       ssd_staging_budget_bytes=1_000_000, **kwargs)


def persistence_worker(root, phase):
    with pytest.MonkeyPatch.context() as patches:
        bundle = loaded_fixture(native.__wrapped__(patches, root), root / "model")
        runtime = CacheManager(bundle, persistent_config(root / "ssd"))
        try:
            fingerprint = runtime.fingerprint(namespace="restart-test")
            assert fingerprint.cold_compatibility
            handle = runtime.create_handle(phase)
            query = (1, 2, 3, 4)
            if phase == "interrupt":
                import mlx_one.engine.cold_prefix as cold

                patches.setattr(cold, "_atomic_json", lambda *args: os._exit(73))
            if phase in {"publish", "interrupt"}:
                with owned(snapshot()) as donor:
                    for cache in handle.bundle.entries:
                        cache.update(*donor.entries[0].state())
                assert runtime.publish_prefix(handle, fingerprint, query)
                assert runtime.cold_prefix.stats()["entries"] == 1
                positions = []
            else:
                positions = []
                for tokens in (query + (5,), (1, 2, 3, 9, 5), (9, 2, 3, 4, 5)):
                    borrower = runtime.create_handle(str(tokens))
                    count = runtime.adopt_prefix(borrower, fingerprint, tokens)
                    assert borrower.bundle.offset == count
                    if count:
                        keys, values = borrower.bundle.entries[0].state()
                        np.testing.assert_array_equal(keys.ravel(), np.arange(2 * count))
                        np.testing.assert_array_equal(values.ravel(), np.arange(1, 2 * count + 1))
                        assert borrower.metadata["prefix_storage_tier"] == "ssd"
                    positions.append(count)
            return {"pid": os.getpid(), "seed": os.environ["PYTHONHASHSEED"],
                    "positions": positions, "compatibility": fingerprint.cold_compatibility,
                    "ram_fingerprint": fingerprint.digest}
        finally:
            runtime.close()
            assert runtime.stats().reserved_bytes == runtime.stats().active_handles == 0


def run_worker(root, phase, seed):
    test_dir = str(Path(__file__).resolve().parent)
    env = {**os.environ, "PYTHONHASHSEED": str(seed),
           "PYTHONPATH": os.pathsep.join(filter(None, (test_dir, os.environ.get("PYTHONPATH"))))}
    code = ("import json, sys; from pathlib import Path; "
            "from test_cold_prefix_runtime import persistence_worker; "
            "print(json.dumps(persistence_worker(Path(sys.argv[1]),sys.argv[2])))")
    return subprocess.run([sys.executable, "-c", code, str(root), phase],
                          env=env, capture_output=True, text=True, timeout=20)


def test_restart_recovers_commits_across_hash_seeds(tmp_path):
    create_artifacts(tmp_path / "model")
    first = run_worker(tmp_path, "publish", 17)
    second = run_worker(tmp_path, "restore", 41)
    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr
    published, restarted = json.loads(first.stdout), json.loads(second.stdout)
    assert published["pid"] != restarted["pid"] and published["seed"] != restarted["seed"]
    assert published["ram_fingerprint"] != restarted["ram_fingerprint"]
    assert published["compatibility"] == restarted["compatibility"]
    assert restarted["positions"] == [4, 3, 0]


def test_restart_ignores_generation_interrupted_before_first_commit(tmp_path):
    create_artifacts(tmp_path / "model")
    stopped = run_worker(tmp_path, "interrupt", 19)
    assert stopped.returncode == 73, stopped.stderr
    assert list((tmp_path / "ssd").glob("*/state.json"))
    assert not (tmp_path / "ssd" / "index.json").exists()
    early_generation = tmp_path / "ssd" / ("a" * 32)
    early_generation.mkdir()
    second = run_worker(tmp_path, "restore", 25)
    assert second.returncode == 0, second.stderr
    assert json.loads(second.stdout)["positions"] == [0, 0, 0]
    assert not list((tmp_path / "ssd").glob("*/state.json"))
    assert not early_generation.exists()
    assert run_worker(tmp_path, "publish", 29).returncode == 0


@pytest.fixture
def persistent_manager(native, tmp_path):
    assets = tmp_path / "model"
    create_artifacts(assets)
    bundle = loaded_fixture(native, assets)
    config = persistent_config(tmp_path / "ssd", ssd_max_entries=2)
    manager = CacheManager(bundle, config)
    fingerprint = manager.fingerprint(namespace="scope")
    assert fingerprint.cold_compatibility
    specs = (LayerStateSpec(0, "full_kv", 1, 2, 2, "float16"),)
    try:
        with owned(snapshot()) as donor:
            assert manager.cold_prefix.put(fingerprint, (1, 2, 3, 4), donor, specs)
            yield manager, fingerprint, donor, specs
    finally:
        manager.close()


@pytest.mark.parametrize("change", ["revision", "tokenizer", "weights", "rope", "key_bits",
                                     "value_bits", "math_chunk", "namespace", "abi",
                                     "speculation", "multimodal"])
def test_persistent_compatibility_rejects_changes(persistent_manager, tmp_path, change):
    manager, published, _, specs = persistent_manager
    bundle = manager.bundle
    namespace = "other" if change == "namespace" else "scope"
    kwargs = {"key_type": "q8_0"} if change == "key_bits" else {}
    if change == "value_bits":
        kwargs["value_type"] = "q4_0"
    elif change == "math_chunk":
        kwargs["prefill_chunk_tokens"] = 512
    elif change == "speculation":
        kwargs["cold_enabled"] = False
    elif change == "multimodal":
        kwargs["multimodal_identity"] = "image"
    if change == "revision":
        bundle = replace(bundle, revision="different-revision")
    elif change in {"tokenizer", "weights"}:
        assets = tmp_path / "changed-assets"
        shutil.copytree(bundle.path, assets)
        if change == "tokenizer":
            (assets / "tokenizer.json").write_text('{"fixture":"tokenizer-b"}')
        else:
            save_file({"weights": np.zeros(2, dtype=np.float16)}, assets / "model.safetensors")
        bundle = loaded_fixture(bundle, assets)
    elif change == "rope":
        bundle.model.config.rope_theta = 100000
    restarted = CacheManager(bundle, manager.config)
    try:
        fingerprint = restarted.fingerprint(namespace=namespace, **kwargs)
        if change == "abi":
            compatibility = json.loads(published.cold_compatibility)
            compatibility["abi"] = "unsupported-abi"
            fingerprint = replace(published, cold_compatibility=canonical_json(compatibility))
        assert restarted.cold_prefix.lookup(fingerprint, (1, 2, 3, 4, 5), specs) is None
    finally:
        restarted.close()


@pytest.mark.parametrize("tamper", [
    "missing_metadata", "unknown_abi", "unknown_metadata", "wrong_boundary",
    "manifest_damage", "payload_bytes",
])
def test_corrupt_persistent_generation_skips_to_valid_shorter_prefix(persistent_manager, tamper):
    manager, fingerprint, _, specs = persistent_manager
    store = manager.cold_prefix
    index_path = store.root / "index.json"
    index = json.loads(index_path.read_text())
    generation = store.root / index["entries"][0]["generation"]
    manifest_path = generation / "state.json"
    manifest = json.loads(manifest_path.read_text())
    if tamper == "manifest_damage":
        manifest_path.write_text("{")
    elif tamper == "payload_bytes":
        path = generation / manifest["payload"]
        data = path.read_bytes()
        path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    else:
        identity = manifest["identity"]
        if tamper == "missing_metadata":
            del identity["compatibility"]
        elif tamper == "unknown_abi":
            identity["compatibility"]["abi"] = "unknown"
        elif tamper == "unknown_metadata":
            manifest["layers"][0]["codec"] = "unknown"
        else:
            identity["boundary"] -= 1
        manifest_path.write_text(canonical_json(manifest))
        record = index["entries"][0]
        record["state_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        record["bytes"] = sum(path.stat().st_size for path in generation.iterdir())
        index["sha256"] = _digest(index["entries"])
        index_path.write_text(canonical_json(index))
    with owned(snapshot(3)) as shorter:
        assert store.put(fingerprint, (1, 2, 3), shorter, specs)
    restarted = ColdPrefixStore(store.root, budget_bytes=store.budget)
    result = restarted.lookup(fingerprint, (1, 2, 3, 4, 5), specs)
    assert result is not None
    reused, restored = result
    with owned(restored):
        assert reused == restored.offset == 3
    assert restarted.rejections == 1 and restarted.hits == 1


def test_mixed_model_root_honors_global_quota_and_lru_after_restart(persistent_manager):
    manager, first, donor, specs = persistent_manager
    store = manager.cold_prefix
    other = CacheManager(replace(manager.bundle, revision="b" * 40), manager.config)
    try:
        second = other.fingerprint(namespace="scope")
        assert other.cold_prefix.put(second, (1, 2, 3, 4), donor, specs)
        entries = json.loads((store.root / "index.json").read_text())["entries"]
        size = sum(record["bytes"] for record in entries)
        for fingerprint in (second, first):
            result = store.lookup(fingerprint, (1, 2, 3, 5), specs)
            assert result is not None
            with owned(result[1]) as restored:
                assert restored.offset == 3
        reopened = ColdPrefixStore(store.root, budget_bytes=size, max_entries=2)
        assert reopened.put(first, (5, 6, 7, 8), donor, specs)
        assert reopened.preview(first, (1, 2, 3, 5)) == 3
        assert reopened.preview(second, (1, 2, 3, 5)) == 0
        assert reopened.stats()["entries"] == 2
        assert reopened.stats()["disk_bytes"] <= size
        assert len(list(store.root.glob("*/*.safetensors"))) == 2
    finally:
        other.close()


def test_rejected_ssd_snapshot_falls_back_to_full_engine_prefill(native, tmp_path):
    assets = tmp_path / "model"
    create_artifacts(assets)
    bundle = loaded_fixture(native, assets)
    config = persistent_config(tmp_path / "ssd")
    options = {"cache_config": config, "cache_namespace": "engine-restart"}
    prompt = "abcdefgh"
    with Engine(bundle, **options) as engine:
        list(engine.stream(prompt[:-1], max_tokens=1, temperature=0))
        assert engine.runtime_stats()["cold_prefix"]["entries"] == 1
    with Engine(bundle, **options) as engine:
        native.model.calls.clear()
        hit = [chunk.token_id for chunk in engine.stream(prompt, max_tokens=1, temperature=0)
               if chunk.token_id is not None]
        assert engine.runtime_stats()["cold_prefix"]["hits"] == 1
        assert native.model.calls[0][0] == (1, 1)

    for path in (tmp_path / "ssd").glob("*/*.safetensors"):
        path.write_bytes(b"corrupt")
    with Engine(bundle, **options) as engine:
        native.model.calls.clear()
        fresh = [chunk.token_id for chunk in engine.stream(prompt, max_tokens=1, temperature=0)
                 if chunk.token_id is not None]
        cold = engine.runtime_stats()["cold_prefix"]
        assert cold["hits"] == 0 and cold["rejections"] >= 1
        assert native.model.calls[0][0] == (1, len(prompt))
        assert hit == fresh


def test_persistent_artifact_proof_rejects_files_changed_after_loading(persistent_manager):
    manager, published, _, specs = persistent_manager
    tokenizer = manager.bundle.path / "tokenizer.json"
    original = tokenizer.stat()
    tokenizer.write_text('{"fixture":"tokenizer-z"}')
    os.utime(tokenizer, ns=(original.st_atime_ns, original.st_mtime_ns))
    restarted = CacheManager(manager.bundle, manager.config)
    try:
        fingerprint = restarted.fingerprint(namespace="scope")
        assert fingerprint.cold_compatibility is None
        assert restarted.cold_prefix.lookup(fingerprint, (1, 2, 3, 4, 5), specs) is None
        modified = replace(published, revision="replacement")
        assert restarted.cold_prefix.lookup(modified, (1, 2, 3, 4, 5), specs) is None
    finally:
        restarted.close()


def test_persistent_identity_survives_checkpoint_relocation(persistent_manager, tmp_path):
    manager, published, _, specs = persistent_manager
    relocated = tmp_path / "relocated"
    shutil.copytree(manager.bundle.path, relocated)
    bundle = replace(loaded_fixture(manager.bundle, relocated), model_id=str(relocated))
    reopened = CacheManager(bundle, manager.config)
    try:
        fingerprint = reopened.fingerprint(namespace="scope")
        assert fingerprint.cold_compatibility == published.cold_compatibility
        assert fingerprint.digest != published.digest
        result = reopened.cold_prefix.lookup(fingerprint, (1, 2, 3, 4, 5), specs)
        assert result is not None
        with owned(result[1]) as restored:
            assert restored.offset == 4
    finally:
        reopened.close()


def test_disk_tier_rejects_paged_and_hybrid_state_without_export(persistent_manager):
    manager, fingerprint, donor, specs = persistent_manager
    store = manager.cold_prefix
    tokens = (1, 2, 3, 4)
    assert not store.put(fingerprint, tokens, donor, specs, page_tokens=16)
    for kind in ("recurrent", "conv", "sliding_kv"):
        unsupported = (replace(specs[0], kind=kind),)
        assert not store.put(fingerprint, tokens, donor, unsupported)
        assert store.lookup(fingerprint, tokens + (5,), unsupported) is None
