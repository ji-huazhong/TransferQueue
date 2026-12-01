# Copyright 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2025 The TransferQueue Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""SimpleStorage payload transport contracts and backend implementations."""

from .base import (
    Operation,
    PayloadPeerInfo,
    PayloadReply,
    PayloadTransfer,
    RequestHeader,
    StorageHandler,
)
from .errors import (
    StorageRejected,
    TransferError,
    TransferTimeout,
)
from .zmq import ZmqPayloadTransfer


def create_payload_transfer(config, *, owner_id, pool=None) -> PayloadTransfer:
    """Create the configured data transport; native TCP is an explicit opt-in."""
    backend = config.get("backend", "zmq")
    if backend == "zmq":
        return ZmqPayloadTransfer(owner_id=owner_id, pool=pool)
    if backend == "tcp":
        try:
            from .tcp import TcpPayloadTransfer
        except ImportError as error:
            raise ImportError(
                "TCP payload transport requires the TransferQueue Rust extension; rebuild the package."
            ) from error
        return TcpPayloadTransfer(
            owner_id=owner_id,
            pool=pool,
            max_inflight_per_peer=config.get("max_inflight_per_peer", 4),
            io_workers=config.get("io_workers", 64),
            receive_lowat=config.get("receive_lowat", 0),
        )
    raise ValueError(f"Unknown SimpleStorage payload transport: {backend!r}")


__all__ = [
    "Operation",
    "PayloadPeerInfo",
    "PayloadReply",
    "PayloadTransfer",
    "RequestHeader",
    "StorageHandler",
    "StorageRejected",
    "TransferError",
    "TransferTimeout",
    "ZmqPayloadTransfer",
    "create_payload_transfer",
]
