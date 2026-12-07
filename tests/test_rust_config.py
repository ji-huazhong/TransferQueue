# SPDX-License-Identifier: Apache-2.0

import pytest
from omegaconf import OmegaConf

from transfer_queue import interface


@pytest.mark.parametrize("value", ["", "true", "rust", "2"])
def test_invalid_backend_environment_fails_before_actor_creation(monkeypatch, value):
    monkeypatch.setattr(interface, "_init_from_existing", lambda: False)
    monkeypatch.setenv("TQ_RUST_BACKEND", value)
    with pytest.raises(ValueError, match="TQ_RUST_BACKEND must be 0 or 1"):
        interface.init()


@pytest.mark.parametrize("config", [{"rust_backend": "true"}, {"rust_backend": 1}, {"controller": {"backend": "rust"}}])
def test_invalid_backend_config_fails_before_actor_creation(monkeypatch, config):
    monkeypatch.setattr(interface, "_init_from_existing", lambda: False)
    monkeypatch.delenv("TQ_RUST_BACKEND", raising=False)
    with pytest.raises(ValueError, match="rust_backend"):
        interface.init(OmegaConf.create(config))


def test_environment_can_disable_rust_without_importing_extension(monkeypatch):
    monkeypatch.setattr(interface, "_init_from_existing", lambda: False)
    monkeypatch.setenv("TQ_RUST_BACKEND", "0")

    class SelectedPython(Exception):
        pass

    def selected(**options):
        raise SelectedPython

    monkeypatch.setattr(interface.TransferQueueController, "options", selected)
    with pytest.raises(SelectedPython):
        interface.init(OmegaConf.create({"rust_backend": True}))


@pytest.mark.parametrize(
    "backend,message",
    [
        ({"storage_backend": "MooncakeStore"}, "requires SimpleStorage"),
        ({"SimpleStorage": {"ssd_offload": {"enabled": True}}}, "does not support SSD offload"),
        ({"SimpleStorage": {"transport": "unknown"}}, "transport is unavailable"),
        ({"SimpleStorage": {"connection_mode": "unknown"}}, "connection_mode"),
        ({"SimpleStorage": {"connection_mode": True}}, "connection_mode"),
    ],
)
def test_unsupported_native_configuration_fails_before_actor_creation(monkeypatch, backend, message):
    pytest.importorskip("transfer_queue._rust")
    monkeypatch.setattr(interface, "_init_from_existing", lambda: False)
    monkeypatch.delenv("TQ_RUST_BACKEND", raising=False)
    with pytest.raises(ValueError, match=message):
        interface.init(OmegaConf.create({"rust_backend": True, "backend": backend}))
