"""Fake WebSocket frames: no API credentials or network."""

import json
from collections import deque

import pytest
from data_manager.options.crypto import CryptoOptionsError
from data_manager.options.crypto_stream import DeribitOptionsStream
from test_crypto_options import client, metadata, ticker


class Socket:
    def __init__(self, frames):
        self.frames = deque(frames)
        self.sent = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def send(self, data):
        self.sent.append(json.loads(data))

    async def recv(self):
        return json.dumps(self.frames.popleft())


def notification(row=None, channel=None):
    return {
        "method": "subscription",
        "params": {
            "channel": channel or f"ticker.{metadata()['instrument_name']}.agg2",
            "data": ticker() if row is None else row,
        },
    }


def setup(frames):
    contract = client([metadata()]).discover("BTC")[0]
    socket = Socket(frames)

    def connect(url, **kwargs):
        assert url == "wss://www.deribit.com/ws/api/v2"
        assert kwargs["max_queue"] == 64
        return socket

    return contract, socket, DeribitOptionsStream(connect=connect)


async def test_subscription_ack_heartbeat_raw_and_shared_normalization():
    contract, socket, stream = setup(
        [
            {
                "id": 100,
                "result": [
                    f"ticker.{metadata()['instrument_name']}.agg2",
                    "instrument.state.option.BTC",
                    "instrument.creation.option.BTC",
                ],
            },
            {"method": "heartbeat", "params": {"type": "test_request"}},
            notification(),
        ]
    )
    gen = stream.ticks((contract,))
    tick = await anext(gen)
    await gen.aclose()
    assert tick.snapshot.mark_iv == 0.6
    assert tick.snapshot.endpoint == "ticker.agg2"
    assert tick.raw == ticker()
    assert [r["method"] for r in socket.sent] == [
        "public/set_heartbeat",
        "public/subscribe",
        "public/test",
    ]


@pytest.mark.parametrize(
    "frame",
    [
        {"error": {"code": 10028}},
        {"id": 100, "result": []},
        notification(channel="ticker.WRONG.agg2"),
        notification(channel="instrument.creation.option.BTC"),
    ],
)
async def test_rejection_mismatch_and_lifecycle_end_session(frame):
    contract, _, stream = setup([frame])
    with pytest.raises(CryptoOptionsError):
        await anext(stream.ticks((contract,)))


async def test_limits_do_not_truncate_or_open_socket():
    contract, socket, stream = setup([])
    for contracts in ((), (contract, contract)):
        with pytest.raises(CryptoOptionsError):
            await anext(stream.ticks(contracts))
    assert socket.sent == []
