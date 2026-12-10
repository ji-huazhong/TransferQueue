# SPDX-License-Identifier: Apache-2.0
"""Native payload execution behind the existing SimpleStorage routing contract."""

import asyncio
from concurrent.futures import ThreadPoolExecutor

import cloudpickle
import msgpack
import ray
import torch
from tensordict import TensorDict

from transfer_queue import _rust
from transfer_queue.storage.payload_transfer import (
    Operation,
    PayloadPeerInfo,
    PayloadReply,
    PayloadTransfer,
    StorageRejected,
    TransferError,
)
from transfer_queue.storage.simple_storage import StorageUnit, StorageUnitData
from transfer_queue.utils.logging_utils import get_logger
from transfer_queue.utils.tensor_utils import _pack_tensor_values
from transfer_queue.utils.zmq_utils import get_node_ip_address

from . import tracing
from .client import Client, _decode_fields, _encode, _prepare

logger = get_logger(__name__)


def _client(endpoint, backend, *, concurrency=8, connection_mode="lazy"):
    from transfer_queue.storage.managers.simple_storage_manager import TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT

    return Client(
        endpoint,
        backend=backend,
        concurrency=concurrency,
        connection_budget=concurrency * (1 if isinstance(endpoint, str) else len(endpoint)),
        timeout=TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT,
        connection_mode=connection_mode,
    )


def _server(config):
    backend = config.get("transport", "zmq")
    ip = get_node_ip_address()
    address = f"tcp://{ip}:*" if backend == "zmq" else f"ucx://{ip}:0"
    return _rust.Server(backend, address, workers=config.get("native_workers", 64))


@ray.remote(num_cpus=1)
class NativeStorageNode:
    """One native service owns the payloads of this node's logical storage units."""

    def __init__(self, config, ranks):
        self.server = _server(config)
        self.client = None
        self.units = {}
        try:
            self.client = _client(self.server.endpoint, config.get("transport", "zmq"), concurrency=1)
            for rank in ranks:
                self.units[rank] = StorageUnit(
                    {
                        **config,
                        "_native_endpoint": self.server.endpoint,
                        "_native_partition": str(rank),
                        "_native_client": self.client,
                    }
                )
        except BaseException:
            self.shutdown()
            raise

    def get_bootstrap_info(self):
        return {rank: unit.get_bootstrap_info() for rank, unit in self.units.items()}

    def start_metrics(self, port=0):
        return [unit.start_metrics(port) for unit in self.units.values()]

    def shutdown(self):
        try:
            for unit in self.units.values():
                unit.shutdown()
            if self.client is not None:
                self.client.close()
        finally:
            self.server.close()


def _batch(data, count):
    # Nested rows are views into a larger storage. Pack their selected values
    # instead of pickling the entire backing storage once per row.
    fields = {
        name: values.cpu() if isinstance(values, torch.Tensor) else _pack_tensor_values(values)
        for name, values in data.items()
    }
    return TensorDict(fields, batch_size=[count])


def _columns(batch, fields):
    result = {}
    for name in fields:
        column = batch.get(name)
        result[name] = list(column.unbind()) if isinstance(column, torch.Tensor) else column.tolist()
    return result


class NativeStorageData(StorageUnitData):
    """The actor retains the native service; administrative work stays on its owner node."""

    def __init__(self, storage_size, config):
        self.storage_size = storage_size
        backend = config.get("transport", "zmq")
        self.partition = config.get("_native_partition", "storage")
        endpoint = config.get("_native_endpoint")
        self.server = None if endpoint else _server(config)
        endpoint = endpoint or self.server.endpoint
        self.client = config.get("_native_client")
        self._owns_client = self.client is None
        try:
            if self._owns_client:
                self.client = _client(endpoint, backend, concurrency=1)
            self.client._call("configure", self.partition, capacity=storage_size)
        except BaseException:
            self.close()
            raise
        self.peer_info = PayloadPeerInfo(
            "rust", {"endpoint": endpoint, "transport": backend, "partition": self.partition}
        )

    @property
    def _active_keys(self):
        return {int(key) for key in self.client.kv_list(self.partition).get(self.partition, {})}

    @property
    def active_key_count(self):
        return self.client._storage_stats(self.partition)[0]["keys"]

    @property
    def field_count(self):
        return self.client._storage_stats(self.partition)[0]["fields"]

    def request_stats(self):
        return self.client._storage_stats(self.partition)[0]["requests"]

    def get_data(self, fields, global_indexes):
        data = self.client.kv_batch_get([str(index) for index in global_indexes], self.partition, fields)
        return _columns(data, fields)

    def put_data(self, field_data, global_indexes):
        self.client._put_columns(
            [str(index) for index in global_indexes],
            self.partition,
            {name: values.cpu() if isinstance(values, torch.Tensor) else values for name, values in field_data.items()},
        )

    def clear(self, keys, fields=None):
        if keys:
            self.client.kv_clear([str(index) for index in keys], self.partition, fields)

    def save_checkpoint(self, path, storage_unit_id):
        self.client._call("save", self.partition, path=str(path))

    def load_checkpoint(self, path):
        return self.client._call("load", self.partition, path=str(path))[0]["data"]

    def validate_checkpoint(self, path):
        self.client._call("validate_checkpoint", self.partition, path=str(path))

    def close(self):
        try:
            if self._owns_client and self.client is not None:
                self.client.close()
        finally:
            if self.server is not None:
                self.server.close()


class NativePayloadTransfer(PayloadTransfer):
    def __init__(self, peers, *, connection_mode="lazy"):
        endpoints = {peer.address["endpoint"]: peer.address["transport"] for peer in peers.values()}
        self._clients = {}
        self._owners = []
        self._executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="tq-native")
        self._closed = False
        try:
            by_transport = {}
            for endpoint, backend in endpoints.items():
                by_transport.setdefault(backend, []).append(endpoint)
            for backend, addresses in by_transport.items():
                owner = _client(addresses, backend, connection_mode=connection_mode)
                self._owners.append(owner)
                self._clients.update((address, owner._for_endpoint(i)) for i, address in enumerate(addresses))
                logger.info(f"Native payload connection startup: {owner.startup_metrics}")
        except BaseException:
            self.shutdown()
            raise

    def listen(self, *, handle, address=None):
        raise NotImplementedError("NativeStorageData owns the native listener")

    async def request(self, peer_info, header, *, send=None):
        return await self._run(self._request, peer_info, header, send)

    async def _run(self, function, *args):
        if self._closed:
            raise TransferError("native payload transfer is closed")
        future = asyncio.get_running_loop().run_in_executor(self._executor, function, *args)
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            # Source and output buffers remain owned until the native operation has drained.
            while not future.done():
                try:
                    await asyncio.shield(future)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            raise

    async def get_batch(self, requests, fields):
        clients = [self._clients[peer.address["endpoint"]] for peer, _, _ in requests]
        try:
            # Drain every layout/transfer before reporting a failure. Each plan
            # retains its immutable source lease and original chunk credit.
            plans = await asyncio.gather(
                *(
                    self._run(
                        client._native.prepare_get,
                        [str(i) for i in indexes],
                        peer.address["partition"],
                        fields,
                        client._chunk_bytes,
                    )
                    for client, (peer, indexes, _) in zip(clients, requests, strict=True)
                ),
                return_exceptions=True,
            )
            for plan in plans:
                if isinstance(plan, BaseException):
                    raise plan
            positions = [positions for _, _, positions in requests]
            count = sum(len(indexes) for _, indexes, _ in requests)

            def decode_group(schema, payload):
                with tracing.stage("python.decode"):
                    columns = _decode_fields(msgpack.unpackb(schema, raw=False), payload, count, clients[0]._native)
                    # Storage returns non-scalar rows as nested tensors. Wrap
                    # completed columns while other groups can still transfer.
                    with tracing.stage("python.decode.storage_tensors"):
                        for name, column in columns.items():
                            if isinstance(column, torch.Tensor) and not column.is_nested and column.ndim > 1:
                                columns[name] = torch.nested.nested_tensor_from_jagged(
                                    column.flatten(0, 1), torch.arange(count + 1) * column.shape[1]
                                )
                    return columns

            if clients[0]._native.direct_rma and all(client is clients[0] for client in clients):
                # Reuse independent column completion and decode while other
                # admitted groups transfer. Each group owns its final row order.
                batch = _rust.ReadBatch.from_batches(plans, positions)

                groups = await self._run(batch.execute_decoded, clients[0]._chunk_budget._native, decode_group)
                columns = {name: value for group in groups for name, value in group.items()}
            else:
                output, schema = _rust.BatchOutput.from_batches(plans, positions)
                results = await asyncio.gather(
                    *(
                        self._run(
                            plan.execute_into,
                            output,
                            index,
                            None if client._chunk_budget is None else client._chunk_budget._native,
                        )
                        for index, (client, plan) in enumerate(zip(clients, plans, strict=True))
                    ),
                    return_exceptions=True,
                )
                for result in results:
                    if isinstance(result, BaseException):
                        raise result
                columns = decode_group(schema, output.finish())
            with tracing.stage("python.decode"):
                return TensorDict(columns, batch_size=[count])
        except (ValueError, RuntimeError) as error:
            if getattr(error, "error_code", None) == "incompatible_layout":
                return None
            if getattr(error, "error_code", None) == "missing_data":
                raise StorageRejected(str(error), missing_key=True) from error
            raise TransferError(str(error)) from error

    def _request(self, peer, header, data):
        if self._closed:
            raise TransferError("native payload transfer is closed")
        client = self._clients[peer.address["endpoint"]]
        partition = peer.address["partition"]
        params = header.params
        keys = [str(index) for index in params["global_indexes"]]
        try:
            if header.operation == Operation.GET:
                parser, args = params.get("data_parser"), params.get("parser_args")
                if parser is None:
                    try:
                        result = client.kv_batch_get(keys, partition, params["fields"])
                        return PayloadReply(payload=_columns(result, params["fields"]))
                    except (ValueError, RuntimeError) as error:
                        if getattr(error, "error_code", None) != "incompatible_layout":
                            raise
                # Python parsers may return heterogeneous values; keep their original row contract.
                _, payload = client._call(
                    "get_rows",
                    partition,
                    keys,
                    select_fields=params["fields"],
                    callback=None if parser is None else cloudpickle.dumps(parser),
                    parser_args=None if args is None else [cloudpickle.dumps(value) for value in args],
                )
                return PayloadReply(payload=cloudpickle.loads(payload[0]))
            if header.operation == Operation.PUT:
                client._put_columns(
                    keys,
                    partition,
                    {
                        name: values.cpu() if isinstance(values, torch.Tensor) else values
                        for name, values in data.items()
                    },
                    data_parser=params.get("data_parser"),
                )
                return PayloadReply()
            batch = _batch(data, len(keys))
            schema, columns = _prepare(batch, len(keys))
            plan = params["merge_plan"]
            response, _ = client._call(
                "update",
                partition,
                keys,
                _encode(columns, 0, len(keys), client._native),
                fields=schema,
                held={name: column["held"] for name, column in plan.items()},
                callback=cloudpickle.dumps((params["merge_fn"], plan)),
            )
            shapes = {
                field["name"]: {
                    "dtype": getattr(torch, field["dtype"]) if field["kind"] == "tensor" else None,
                    "shapes": field["shapes"] if field["kind"] == "tensor" else None,
                }
                for field in response["fields"]
            }
            return PayloadReply(meta={"stored_shapes": shapes})
        except (ValueError, RuntimeError) as error:
            missing = header.operation == Operation.GET and getattr(error, "error_code", None) == "missing_data"
            if missing:
                raise StorageRejected(str(error), missing_key=True) from error
            raise TransferError(str(error)) from error

    def shutdown(self):
        self._closed = True
        self._executor.shutdown(wait=True, cancel_futures=True)
        for owner in self._owners:
            owner.close()
