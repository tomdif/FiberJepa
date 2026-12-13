"""Loopback-only policy server for the public BEHAVIOR evaluator protocol."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import http
import json
from pathlib import Path

import msgpack
import numpy as np
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

HEAD = "robot_r1::robot_r1:zed_link:Camera:0::"
STATE = "robot_r1::proprio"
CHUNK = "__action_chunk_size__"


def decode(obj):
    if b"__ndarray__" in obj or b"__npgeneric__" in obj:
        dtype = np.dtype(obj[b"dtype"])
        if dtype.kind not in "biuf":
            raise ValueError("Non-numeric array")
        if b"__npgeneric__" in obj:
            return dtype.type(obj[b"data"])
        return np.frombuffer(obj[b"data"], dtype=dtype).reshape(obj[b"shape"])
    return obj


def pack(obj):
    if not isinstance(obj, np.ndarray) or obj.dtype.kind not in "biuf":
        raise TypeError("Only numeric action arrays are supported")
    return {
        b"__ndarray__": True,
        b"dtype": obj.dtype.str,
        b"data": obj.tobytes(),
        b"shape": obj.shape,
    }


def step(agents, obs):
    states = obs[STATE]
    rgb = obs[HEAD + "rgb"]
    depth = obs[HEAD + "depth_linear"]
    if len(states) != len(agents):
        raise ValueError("Batch size changed within an episode")
    count = int(obs.get(CHUNK, 1))
    if not (1 <= count <= 32):
        raise ValueError("Unsupported replay chunk")
    planned = np.asarray(
        [agent.act(states[i], rgb[i], depth[i], count) for i, agent in enumerate(agents)],
        np.float32,
    )
    if planned.shape != (len(states), count, 23) or not np.isfinite(planned).all():
        raise ValueError("Bad action")
    result = {"action": planned[:, 0]}
    if CHUNK in obs:
        result["action_chunk"] = planned
    return result


def snapshot(agents, obs, reply):
    """Record only generated commands, phase and hashes of the allowed inputs."""
    frames = [obs[STATE], obs[HEAD + "rgb"], obs[HEAD + "depth_linear"]]
    u = reply.get("action_chunk", reply["action"][:, None])
    batch = []
    for j, agent in enumerate(agents):
        h = hashlib.sha256()
        for frame in frames:
            h.update(np.ascontiguousarray(frame[j]).tobytes())
        batch.append(
            dict(
                frame=h.hexdigest(),
                before=agent.t - u.shape[1],
                phase=agent.phase,
                attempts=agent.attempts,
                alignment=None if agent.align is None else float(agent.align),
                detours=agent.navigation.detours,
                actions=u[j].tolist(),
            )
        )
    return batch


def health(conn, request):
    if request.path == "/healthz":
        return conn.respond(http.HTTPStatus.OK, "OK\n")


async def run(args):
    from .policy import Policy

    model = json.loads((args.models / "response.json").read_text())
    with np.load(args.models / "forecast.npz", allow_pickle=False) as f:
        weights = dict(f)

    if args.audit is not None:
        args.audit.touch(exist_ok=False)

    async def serve_policy(socket):
        try:
            await session(socket)
        except ConnectionClosed:
            # The evaluator can tear down a session without a websocket close frame.
            return

    async def session(socket):
        await socket.send(msgpack.packb({}))
        agents = None
        async for message in socket:
            obs = msgpack.unpackb(message, object_hook=decode, strict_map_key=False)
            if obs.get("reset", False):
                agents = None
                continue
            if agents is None:
                print({k: np.shape(v) for k, v in obs.items()}, flush=True)
                agents = [
                    Policy(model, weights, args.planner, i, args.debug)
                    for i in range(len(obs[STATE]))
                ]
            reply = step(agents, obs)
            if args.audit is not None:
                entry = snapshot(agents, obs, reply)
                with args.audit.open("a") as output:
                    output.write(json.dumps(entry, allow_nan=False, separators=(",", ":")) + "\n")
            await socket.send(msgpack.packb(reply, default=pack))

    async with serve(
        serve_policy,
        "127.0.0.1",
        args.port,
        compression=None,
        max_size=192 * 1024 * 1024,
        process_request=health,
        ping_timeout=300,
    ) as server:
        print("Policy ready", args.planner, flush=True)
        await server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models/behavior"))
    parser.add_argument("--port", type=int, default=8111)
    parser.add_argument("--planner", choices=("fiber", "linear", "direct"), default="fiber")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--audit", type=Path)
    asyncio.run(run(parser.parse_args()))
