"""Opt-in byte-bounded SSD prefix tier with immutable safetensors generations.

The existing RAM indexes remain owners of live GPU state. This tier holds no GPU
references; restoration is staged and charged before atomic owner adoption.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import uuid
from dataclasses import replace
from pathlib import Path

from safetensors import SafetensorError

from mlx_one.engine.cache import CacheBundle
from mlx_one.engine.components import (
    FullKVComponent,
    _snapshot_lock,
    load_snapshot,
    save_snapshot,
)

COLD_PREFIX_VERSION='native-cold-prefix-v1'
PERSISTENT_PREFIX_ABI = "dense-b1-fp16-safetensors-v1"
_INVALID_SNAPSHOT = (OSError, ValueError, TypeError, KeyError, OverflowError,
                     RuntimeError, SafetensorError)


def _hex_id(value, length):
    return (isinstance(value, str) and len(value) == length
            and all(c in '0123456789abcdef' for c in value))


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _storage_key(fingerprint):
    compatibility = fingerprint.cold_compatibility
    if compatibility is None:
        return fingerprint.digest
    fields = json.loads(compatibility)
    if not isinstance(fields, dict) or fields.get("abi") != PERSISTENT_PREFIX_ABI:
        raise ValueError("unsupported persistent prefix ABI")
    return _digest(fields)


def _snapshot_identity(fingerprint, tokens, page_tokens):
    if fingerprint.cold_compatibility is not None:
        prefix = {"compatibility": json.loads(fingerprint.cold_compatibility),
                  "boundary": len(tokens), "tokens_sha256": _digest(list(tokens))}
        return {**prefix, "prefix_sha256": _digest(prefix)}
    return {'fingerprint': fingerprint.digest, 'prefix_version': COLD_PREFIX_VERSION,
            'tokens_sha256': _digest(list(tokens)), 'page_tokens': page_tokens,
            'writer_pid': os.getpid()}


def _dense_specs(specs):
    return bool(specs) and all(
        s.kind == "full_kv" and s.num_kv_heads and s.key_head_dim
        and s.key_head_dim == s.value_head_dim and s.dtype in {None, "float16"}
        for s in specs)


def _allows_snapshot(fingerprint):
    return (fingerprint.cold_enabled and fingerprint.multimodal_identity is None
            and fingerprint.key_type == fingerprint.value_type == "f16"
            and (fingerprint.cold_compatibility is None
                 or fingerprint.cold_source_digest == fingerprint.digest))


def _generation_directory(path):
    return (_hex_id(path.name, 32) and not path.is_symlink() and path.is_dir()
            and not (path / ".state.lock").is_symlink() and (path / ".state.lock").is_file())


def _empty_generation(path):
    return (_hex_id(path.name, 32) and not path.is_symlink() and path.is_dir()
            and not any(path.iterdir()))


def _atomic_json(path,data):
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix=".index-",
                                         suffix=".tmp", delete=False) as file:
            temporary=Path(file.name)
            file.write(json.dumps(data,sort_keys=True))
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary,path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def canonical_snapshot(bundle,specs):
    """Export only committed dense FP16 state."""
    import mlx.core as mx

    from mlx_one.engine.transactions import component_tensors

    staged=[]
    try:
        if len(bundle.entries)!=len(specs) or len({c.offset for c in bundle.entries})!=1:
            raise ValueError('cold snapshot topology or committed boundary mismatch')
        for cache,spec in zip(bundle.entries,specs,strict=True):
            tensors = component_tensors(cache)
            if len(tensors) != 2 or any(t.dtype != mx.float16 for t in tensors):
                raise ValueError("cold snapshot requires dense FP16 keys and values")
            component = FullKVComponent()
            staged.append(component)
            component.update(*(tensor[:, :, :cache.offset, :] for tensor in tensors))
            component.validate(spec)
        mx.eval(*(t for c in staged for t in component_tensors(c)))
        return CacheBundle(tuple(staged))
    except BaseException:
        CacheBundle(tuple(staged)).release()
        raise


class ColdPrefixStore:
    def __init__(self,directory,*,budget_bytes,max_entries=128,staging_bytes=256*1024**2):
        if min(budget_bytes,max_entries,staging_bytes)<1:
            raise ValueError('cold prefix tier requires positive byte and entry limits')
        self.root=Path(directory).expanduser().resolve()
        self.budget=budget_bytes
        self.max_entries=max_entries
        self.staging=staging_bytes
        self.hits=self.misses=self.rejections=0
        if self.root.is_dir():
            try:
                with _snapshot_lock(self.root, exclusive=True):
                    self._collect({record["generation"] for record in self._index()})
            except _INVALID_SNAPSHOT:
                pass

    def _index(self):
        path=self.root/'index.json'
        if path.is_symlink():
            raise ValueError('cold index cannot be a symbolic link')
        if not path.exists():
            if any(p.name != ".state.lock" and not _generation_directory(p)
                   and not _empty_generation(p)
                   and not (p.name.startswith(".index-") and p.suffix == ".tmp"
                            and not p.is_symlink() and p.is_file())
                   for p in self.root.iterdir()):
                raise ValueError("SSD cache directory must be dedicated to prefix storage")
            return []
        if not path.is_file() or path.stat().st_size>16*1024**2:
            raise ValueError('cold index metadata exceeds limit')
        data=json.loads(path.read_text())
        records = data.get('entries') if isinstance(data, dict) else None
        if (not isinstance(records, list) or data.get('schema') != COLD_PREFIX_VERSION
                or data.get('sha256') != _digest(records)):
            raise ValueError('cold index checksum/schema mismatch')
        valid = []
        generations = set()
        for r in records:
            if (not isinstance(r, dict) or not _hex_id(r.get('generation'), 32)
                    or r['generation'] in generations or not _hex_id(r.get('identity'), 64)
                    or not _hex_id(r.get('state_sha256'), 64)
                    or type(r.get('bytes')) is not int or r['bytes'] < 1
                    or type(r.get('complete_state')) is not bool
                    or type(r.get('page_tokens')) is not int or r['page_tokens'] < 0
                    or not isinstance(r.get('tokens'),list)
                    or not r['tokens']
                    or any(type(t) is not int or t<0 for t in r['tokens'])):
                continue
            generations.add(r['generation'])
            valid.append(r)
        return valid

    def _manifest_path(self, record):
        return self.root / record["generation"] / "state.json"

    def _recency(self, record):
        try:
            return self._manifest_path(record).lstat().st_mtime_ns
        except OSError:
            return -1

    def _collect(self, live):
        for path in self.root.iterdir():
            if path.name not in live and _generation_directory(path):
                shutil.rmtree(path)
            elif path.name not in live and _empty_generation(path):
                path.rmdir()
            elif (path.name.startswith(".index-") and path.suffix == ".tmp"
                  and not path.is_symlink() and path.is_file()):
                path.unlink(missing_ok=True)

    @staticmethod
    def _match(record,identity,tokens,minimum):
        if record['identity']!=identity:
            return 0
        count=0
        for a,b in zip(record['tokens'],tokens[:-1],strict=False):
            if a!=b:
                break
            count+=1
        return count if count>=minimum else 0

    def preview(self,fingerprint,tokens,*,minimum=1):
        if not _allows_snapshot(fingerprint):
            return 0
        try:
            with _snapshot_lock(self.root, exclusive=False):
                key = _storage_key(fingerprint)
                for count, record in self._candidates(key, tokens, minimum):
                    try:
                        self._validated_manifest(record, fingerprint)
                    except _INVALID_SNAPSHOT:
                        continue
                    return count
        except _INVALID_SNAPSHOT:
            pass
        return 0

    def put(self,fingerprint,tokens,bundle,specs,*,page_tokens=0,cancelled=lambda:False):
        if (not tokens or not _allows_snapshot(fingerprint) or not _dense_specs(specs)
                or page_tokens or bundle.offset != len(tokens) or cancelled()
                or any(type(token) is not int or token < 0 for token in tokens)
                or any(hasattr(cache, "_blocks") or getattr(cache, "draft", None) is not None
                       for cache in bundle.entries)):
            return False
        specs = tuple(replace(s, dtype="float16") for s in specs)
        key = _storage_key(fingerprint)
        estimate=bundle.allocated_nbytes*4+len(tokens)*16+65536
        if estimate>self.staging:
            self.rejections+=1
            return False
        canonical=None
        generation=uuid.uuid4().hex
        directory=self.root/generation
        published=False
        with _snapshot_lock(self.root,exclusive=True):
            records=self._index()
            try:
                if shutil.disk_usage(self.root).free<estimate:
                    self.rejections+=1
                    return False
                canonical=canonical_snapshot(bundle,specs)
                save_snapshot(directory,canonical,
                    identity=_snapshot_identity(fingerprint,tokens,page_tokens),
                    tensor_format='safetensors')
                size=sum(p.stat().st_size for p in directory.iterdir() if p.is_file())
                if size > self.budget or size * 4 > self.staging:
                    return False
                record={'identity':key,'generation':generation,'tokens':list(tokens),
                    'bytes':size,'complete_state':False,
                    'page_tokens':page_tokens,'state_sha256':hashlib.sha256(
                        (directory/'state.json').read_bytes()).hexdigest()}
                retained=[r for r in records if (r['identity'],r['tokens'])!=(record['identity'],
                                                                                          record['tokens'])]
                retained.sort(key=self._recency)
                retained.append(record)
                while (len(retained)>self.max_entries
                       or sum(r['bytes'] for r in retained)>self.budget):
                    retained.pop(0)
                _sync_directory(self.root)
                if cancelled():
                    return False
                _atomic_json(self.root/'index.json',{'schema':COLD_PREFIX_VERSION,
                    'entries':retained,'sha256':_digest(retained)})
                published=True
                _sync_directory(self.root)
                # Only exclusively locked writers collect obsolete/orphan generations.
                self._collect({r['generation'] for r in retained})
                return True
            finally:
                if canonical is not None:
                    canonical.release()
                if not published:
                    shutil.rmtree(directory,ignore_errors=True)

    def _within_policy(self, record):
        return (not record["complete_state"] and not record["page_tokens"]
                and record["bytes"] <= self.budget and record["bytes"] * 4 <= self.staging)

    def _candidates(self, key, tokens, minimum):
        matches = ((self._match(record, key, tokens, minimum), record)
                   for record in self._index() if self._within_policy(record))
        return sorted((pair for pair in matches if pair[0]), key=lambda pair: -pair[0])

    def _validated_manifest(self, record, fingerprint):
        directory=self.root/record['generation']
        if not _generation_directory(directory):
            raise ValueError('invalid cold generation directory')
        # Validate actual sizes and types before reading even the manifest.
        files = tuple(directory.iterdir())
        if any(p.is_symlink() or not p.is_file() for p in files):
            raise ValueError('cold generation requires regular files')
        if sum(p.stat().st_size for p in files)!=record['bytes']:
            raise ValueError('cold generation byte accounting mismatch')
        raw_manifest = (directory / "state.json").read_bytes()
        if hashlib.sha256(raw_manifest).hexdigest() != record['state_sha256']:
            raise ValueError('cold state manifest checksum mismatch')
        manifest = json.loads(raw_manifest)
        identity = _snapshot_identity(fingerprint, record['tokens'], 0)
        if not isinstance(manifest, dict):
            raise ValueError("invalid cold snapshot manifest")
        name = manifest.get("payload")
        layers = manifest.get("layers")
        if (set(manifest) != {"schema_version", "identity", "layers", "payload",
                              "tensor_format", "sha256"}
                or manifest.get("schema_version") != "hybrid-state-v2"
                or manifest.get("tensor_format") != "safetensors"
                or manifest.get("identity") != identity
                or not isinstance(name, str) or not name.startswith("tensors-")
                or not name.endswith(".safetensors") or not _hex_id(name[8:-12], 32)
                or {p.name for p in files} != {".state.lock", "state.json", name}
                or not _hex_id(manifest.get("sha256"), 64)
                or not isinstance(layers, list) or not layers
                or any(not isinstance(layer, dict) or layer.get("kind") != "full_kv"
                       or set(layer) != {"kind", "offset", "window", "kernel_size",
                                         "window_start", "capabilities", "tensors"}
                       or type(layer.get("offset")) is not int
                       or layer.get("offset") != len(record["tokens"])
                       or layer.get("window") is not None or layer.get("kernel_size") is not None
                       for layer in layers)):
            raise ValueError("incompatible cold snapshot format, boundary or identity")
        return manifest

    def _restore(self, record, fingerprint, specs, count):
        manifest = self._validated_manifest(record, fingerprint)
        specs = tuple(replace(s, dtype="float16") for s in specs)
        restored = load_snapshot(self.root / record["generation"], identity=manifest["identity"],
                                 expected_specs=specs, expected_manifest=manifest)
        try:
            if restored.offset!=len(record['tokens']):
                raise ValueError('cold committed token identity mismatch')
            if restored.offset!=count and not restored.trim(restored.offset-count):
                raise ValueError('cold snapshot cannot trim to matching boundary')
            return count,restored
        except BaseException:
            restored.release()
            raise

    def lookup(self, fingerprint, tokens, specs, *, minimum=1):
        if not _allows_snapshot(fingerprint) or not _dense_specs(specs):
            return None
        try:
            with _snapshot_lock(self.root, exclusive=False):
                key = _storage_key(fingerprint)
                for count, record in self._candidates(key, tokens, minimum):
                    try:
                        restored = self._restore(record, fingerprint, specs, count)
                    except _INVALID_SNAPSHOT:
                        self.rejections += 1
                        continue
                    self.hits += 1
                    try:
                        os.utime(self._manifest_path(record), follow_symlinks=False)
                    except OSError:
                        pass
                    return restored
        except _INVALID_SNAPSHOT:
            self.rejections += 1
        self.misses += 1
        return None

    def stats(self):
        try:
            with _snapshot_lock(self.root, exclusive=False):
                records = self._index()
        except _INVALID_SNAPSHOT:
            records = []
        return {"entries": len(records), "disk_bytes": sum(r["bytes"] for r in records),
                "budget_bytes": self.budget, "staging_budget_bytes": self.staging,
                "hits": self.hits, "misses": self.misses, "rejections": self.rejections}

    def clear(self):
        with _snapshot_lock(self.root,exclusive=True):
            self._index()
            _atomic_json(self.root/'index.json',{'schema':COLD_PREFIX_VERSION,
                'entries':[],'sha256':_digest([])})
            _sync_directory(self.root)
            self._collect(set())
