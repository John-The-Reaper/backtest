"""One bounded, public Deribit WebSocket session; reconnect policy stays with caller."""

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict

from .crypto import (
    CryptoOptionContract,
    CryptoOptionsError,
    CryptoOptionSnapshot,
    DeribitOptionsClient,
)


class CryptoOptionTick(BaseModel):
    model_config = ConfigDict(frozen=True)
    snapshot: CryptoOptionSnapshot
    raw: dict[str, Any]


class DeribitOptionsStream:
    """Public agg2 (2s) full tickers, subscription ACKs, heartbeat/test requests.

    No private endpoints, unbounded queue, implicit reconnect, or order methods.
    A disconnect invalidates the session: caller must not reuse its cache as live.
    Lifecycle notifications end the session so the caller can rediscover contracts.
    """

    def __init__(self, *, connect: Callable | None = None, max_contracts: int = 2000):
        if not 1 <= max_contracts <= 2000:
            raise ValueError("max_contracts must be between 1 and 2000")
        self.connect = connect
        self.max_contracts = max_contracts

    async def ticks(
        self, contracts: tuple[CryptoOptionContract, ...]
    ) -> AsyncIterator[CryptoOptionTick]:
        if not contracts or len(contracts) > self.max_contracts:
            raise CryptoOptionsError(
                "Contract limit exceeded or empty universe; no silent truncation"
            )
        by_name = {c.instrument_name: c for c in contracts}
        assets = {c.base_currency for c in contracts}
        if len(by_name) != len(contracts) or len(assets) != 1:
            raise CryptoOptionsError("One asset and unique names required per socket")
        connect = self.connect
        if connect is None:
            from websockets.legacy.client import connect

        channels = [f"ticker.{name}.agg2" for name in by_name]
        asset = next(iter(assets))
        channels += [f"instrument.state.option.{asset}", f"instrument.creation.option.{asset}"]
        batches = [channels[i : i + 200] for i in range(0, len(channels), 200)]
        try:
            async with connect(
                "wss://www.deribit.com/ws/api/v2",
                open_timeout=20,
                ping_interval=20,
                ping_timeout=20,
                close_timeout=5,
                max_size=4_000_000,
                max_queue=64,
            ) as ws:
                pending: dict[int, list[str]] = {}
                await ws.send(
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 1,
                            "method": "public/set_heartbeat",
                            "params": {"interval": 30},
                        }
                    )
                )
                batch_index = 0

                # Send the next batch only after its ACK. Receiver keeps draining
                # ticker messages between ACKs, avoiding initial-stream deadlock.
                async def subscribe():
                    nonlocal batch_index
                    request_id = 100 + batch_index
                    batch = batches[batch_index]
                    pending[request_id] = batch
                    await ws.send(
                        json.dumps(
                            {
                                "jsonrpc": "2.0",
                                "id": request_id,
                                "method": "public/subscribe",
                                "params": {"channels": batch},
                            }
                        )
                    )
                    batch_index += 1

                await subscribe()
                ack_deadline = asyncio.get_running_loop().time() + 30
                while True:
                    message = json.loads(await asyncio.wait_for(ws.recv(), timeout=60))
                    if "error" in message:
                        raise CryptoOptionsError("Deribit WebSocket RPC rejected")
                    if message.get("id") in pending:
                        expected = pending.pop(message["id"])
                        if not isinstance(message.get("result"), list) or set(
                            message["result"]
                        ) != set(expected):
                            raise CryptoOptionsError("Deribit incomplete subscription ACK")
                        if batch_index < len(batches):
                            await asyncio.sleep(0.25)
                            await subscribe()
                        ack_deadline = asyncio.get_running_loop().time() + 30
                    if pending and asyncio.get_running_loop().time() > ack_deadline:
                        raise CryptoOptionsError("Deribit subscription ACK timeout")
                    if message.get("method") == "heartbeat":
                        if message.get("params", {}).get("type") == "test_request":
                            await ws.send(
                                json.dumps(
                                    {
                                        "jsonrpc": "2.0",
                                        "id": 2,
                                        "method": "public/test",
                                        "params": {},
                                    }
                                )
                            )
                        continue
                    if message.get("method") != "subscription":
                        continue
                    params = message.get("params", {})
                    channel = params.get("channel", "")
                    if channel.startswith("instrument."):
                        raise CryptoOptionsError("Deribit instrument lifecycle changed; rediscover")
                    raw = params.get("data")
                    name = raw.get("instrument_name") if isinstance(raw, dict) else None
                    if name not in by_name or channel != f"ticker.{name}.agg2":
                        raise CryptoOptionsError("Deribit unexpected ticker identity/channel")
                    snapshot = DeribitOptionsClient.normalize_ticker(
                        by_name[name],
                        raw,
                        fetched_at=datetime.now(UTC),
                        endpoint="ticker.agg2",
                    )
                    yield CryptoOptionTick(snapshot=snapshot, raw=raw)
        except CryptoOptionsError:
            raise
        except Exception as exc:
            raise CryptoOptionsError(f"Deribit stream: {type(exc).__name__}") from exc
