"""Stream Parquet shards once with transient retry, row-group resume, and clean handle teardown."""

from __future__ import annotations

import hashlib, http.client, importlib, math, random, time
from collections.abc import Iterator
import pyarrow as pa, pyarrow.parquet as pq

RETRYABLE_HTTP_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
PERMANENT_EXC_TYPES = (FileNotFoundError, PermissionError, IsADirectoryError, NotADirectoryError, ValueError, TypeError, pa.ArrowInvalid, pa.ArrowKeyError, pa.ArrowTypeError, pa.ArrowNotImplementedError)
OPT_TRANSPORT_SPECS = (
    ("httpx", "TransportError"), ("httpcore", "ProtocolError"), ("httpcore", "NetworkError"), ("httpcore", "TimeoutException"), ("aiohttp", "ClientError"),
    ("httpx2", "TransportError"), ("httpcore2", "ProtocolError"), ("httpcore2", "NetworkError"), ("httpcore2", "TimeoutException"),
)

def iter_once_parquet_rows(shards: list[str], *, required_cols: tuple[str, ...], optional_cols: tuple[str, ...] = (), fs: object | None = None, max_retries: int = 5, retry_base_sec: float = 0.5, shuffle_seed: int | None = None) -> Iterator[dict[str, object]]:
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise ValueError("max_retries must be a non-negative int")
    if isinstance(retry_base_sec, bool) or not isinstance(retry_base_sec, (int, float)) or not math.isfinite(retry_base_sec) or retry_base_sec < 0.0:
        raise ValueError("retry_base_sec must be a finite non-negative number")
    if shuffle_seed is not None and (isinstance(shuffle_seed, bool) or not isinstance(shuffle_seed, int)):
        raise ValueError("shuffle_seed must be None or an int")

    def load_opt_transport() -> tuple[type[BaseException], ...]:
        found: list[type[BaseException]] = []
        for mod_name, attr_name in OPT_TRANSPORT_SPECS:
            try:
                exc_cls = getattr(importlib.import_module(mod_name), attr_name)
            except (ImportError, AttributeError):
                continue
            if isinstance(exc_cls, type) and issubclass(exc_cls, BaseException):
                found.append(exc_cls)
        return tuple(found)
    transient_types = (OSError, TimeoutError, pa.ArrowException, http.client.IncompleteRead, *load_opt_transport())

    def collect_chain(exc: BaseException) -> list[BaseException]:
        nodes: list[BaseException] = []
        seen, queue = {id(exc)}, [(exc, 0)]
        while queue:
            cur, depth = queue.pop(0)
            nodes.append(cur)
            if depth >= 8:
                continue
            for nxt in (cur.__cause__, cur.__context__):
                if nxt is not None and id(nxt) not in seen:
                    seen.add(id(nxt))
                    queue.append((nxt, depth + 1))
        return nodes
    def safe_attr(obj: object, name: str) -> object:
        try:
            return getattr(obj, name, None)
        except Exception:
            return None

    def is_retryable(exc: BaseException) -> bool:
        chain = collect_chain(exc)
        if any(isinstance(n, PERMANENT_EXC_TYPES) for n in chain):
            return False
        for node in chain:
            resp = safe_attr(node, "response")
            cands = (safe_attr(resp, "status_code"), safe_attr(node, "status_code"), safe_attr(node, "status"), safe_attr(node, "code"))
            statuses = [v for v in cands if isinstance(v, int) and not isinstance(v, bool) and 400 <= v <= 599]
            if statuses:
                return statuses[0] in RETRYABLE_HTTP_STATUSES
        return any(isinstance(n, transient_types) for n in chain)

    def iter_rg(pf: pq.ParquetFile, rg_idx: int, cols: list[str], start_row: int) -> Iterator[dict[str, object]]:
        seen_rows = 0
        for batch in pf.iter_batches(batch_size=2048, row_groups=[rg_idx], columns=cols):
            n_rows = batch.num_rows
            if seen_rows + n_rows > start_row:
                yield from batch.to_pylist()[max(start_row - seen_rows, 0):]
            seen_rows += n_rows
    def close_pf(pf: object | None) -> None:
        if pf is not None:
            try:
                pf.close()
            except Exception:
                pass

    def stream_attempt(shard: str, shard_fs: object | None, state: dict[str, int]) -> Iterator[dict[str, object]]:
        pf: pq.ParquetFile | None = None
        try:
            pf = pq.ParquetFile(shard, filesystem=shard_fs)
            avail = set(pf.schema_arrow.names)
            if not (set(required_cols) <= avail):
                raise ValueError(f"Missing required columns {sorted(set(required_cols) - avail)} in {shard}")
            cols = list(dict.fromkeys([*required_cols, *(c for c in optional_cols if c in avail)]))
            rgs = list(range(pf.num_row_groups))
            if shuffle_seed is not None and len(rgs) > 1:
                random.Random(shuffle_seed ^ int.from_bytes(hashlib.blake2b(shard.encode("utf-8"), digest_size=8).digest(), "little")).shuffle(rgs)
            while state["rg"] < len(rgs):
                for row in iter_rg(pf, rgs[state["rg"]], cols, state["row"]):
                    state["row"], state["attempt"] = state["row"] + 1, 0
                    yield row
                state["rg"], state["row"], state["attempt"] = state["rg"] + 1, 0, 0
            state["done"] = 1
        finally:
            close_pf(pf)

    def iter_shard(shard: str, active_fs: object | None) -> Iterator[dict[str, object]]:
        shard_fs = active_fs if shard.startswith("hf://") else None
        state = {"rg": 0, "row": 0, "attempt": 0, "done": 0}
        while not state["done"]:
            try:
                yield from stream_attempt(shard, shard_fs, state)
            except Exception as exc:
                if state["attempt"] >= max_retries or not is_retryable(exc):
                    raise
                time.sleep(retry_base_sec * (2 ** state["attempt"]))
                state["attempt"] += 1

    def stream() -> Iterator[dict[str, object]]:
        active_fs = fs
        if active_fs is None and any(s.startswith("hf://") for s in shards):
            active_fs = importlib.import_module("huggingface_hub").HfFileSystem()
        for shard in shards:
            yield from iter_shard(shard, active_fs)
    return stream()
