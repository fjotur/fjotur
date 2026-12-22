"""Run one device: an engine, its device agent, and the server in front of it.

    FJOTUR_SECRET=... python -m fjotur.serve --name y --weights <repo> [--peer x=127.0.0.1:5001]
        [--engine torch --device mps --dtype bfloat16]

The secret comes from the environment, never from the command line, where
other users of the machine could read it. The server listens on the loopback
address unless ``--bind`` and ``--allow-non-loopback`` say otherwise.

It prints ``READY <port>`` once it is listening and stops when its standard
input closes, so it does not outlive whatever started it.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import platform
import sys
import threading
import time

from .agent import DeviceAgent
from .transport import AgentServer, RemoteAgent

SECRET_VARIABLE = "FJOTUR_SECRET"


def _mlx(args):
    if args.device or args.dtype:
        raise SystemExit("the mlx engine takes neither --device nor --dtype")
    from .engines.mlx import MlxEngine

    return MlxEngine(stay_warm=args.stay_warm)


def _torch(args):
    if not args.device or not args.dtype:
        raise SystemExit("the torch engine needs --device (cpu, mps, cuda) and --dtype (float32, float16, bfloat16)")
    from .engines.torch import TorchEngine

    return TorchEngine(one_card(args.device), args.dtype)


def _transformers(args):
    if not args.device or not args.dtype:
        raise SystemExit("the transformers engine needs --device (cpu, mps, cuda) and --dtype (float32, float16, bfloat16)")
    from .engines.transformers import TransformersEngine

    return TransformersEngine(one_card(args.device), args.dtype)


def one_card(device: str | None, environ=os.environ) -> str | None:
    """``cuda:<n>``: this process sees only that card (as ``nvidia-smi`` numbers them, by PCI bus) and calls it
    ``cuda``, so the engine needs no card number. Done before PyTorch is loaded, which reads these once."""
    if isinstance(device, str) and device.startswith("cuda:") and device[5:].isdigit():
        environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        environ["CUDA_VISIBLE_DEVICES"] = device[5:]
        return "cuda"
    return device


def _whole(args):
    if args.dtype:
        raise SystemExit("the whole-number engine takes no --dtype: its numbers are whole ones")
    if not args.whole_models:
        raise SystemExit("the whole-number engine needs --whole-models: the directory its files of whole numbers are in")
    import pathlib

    from .engines.whole.engine import WholeEngine

    if args.device:  # computed where PyTorch computes (a graphics card); otherwise by this machine's processor
        import torch

        from .engines import makers
        from .engines.whole.card import Card

        device = one_card(args.device)
        maker = makers.for_device(device, torch, untried=os.environ.get("FJOTUR_UNTRIED_CARDS") == "1", system=makers.this_system())
        core = Card(device, weights=args.card_weights, fused=False if args.card_separate_steps else None, maker=maker)
    else:
        if args.card_weights:
            raise SystemExit("--card-weights is for the whole-number engine on a card (--device)")
        from .engines.whole.forward import Processor

        from .host.limits import processors_here

        most = None
        if args.node is not None:  # before the engine starts its threads: they, and the weights' pages, stay on the node
            from .host.numa import nodes_for

            most = nodes_for(platform.system()).bind(args.node)
        if args.threads == "measured":
            core = Processor(most=processors_here(most or os.cpu_count()) or 8)  # it times itself on the first model it holds whole
        else:
            one, _, several = args.threads.partition(",")
            core = Processor((int(one), int(several or one)))
    directory = pathlib.Path(args.whole_models)
    # where nothing is said, a job writing alone guesses its next tokens from its own text (the engine's own default)
    as_asked = {"guesses": None} if args.one_token_a_pass else {}
    return WholeEngine(lambda weights: directory / (weights.replace("/", "--") + ".npz"), core, room=args.context, **as_asked)


ENGINES = {"mlx": _mlx, "torch": _torch, "transformers": _transformers, "whole": _whole}  # by the name given to --engine


def _engine(args):
    if args.engine not in ENGINES:
        raise SystemExit(f"unknown engine: {args.engine} (there are: {', '.join(sorted(ENGINES))})")
    return ENGINES[args.engine](args)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True, help="what other devices call this one")
    parser.add_argument("--engine", default="mlx", help="mlx, torch, transformers (a model as published, whole on one device, computed by that library), or whole (the whole-number model, the same on every processor)")
    parser.add_argument("--whole-models", default=None, help="for whole: the directory holding <weights with / as -->.npz, the model's file of whole numbers")
    parser.add_argument("--context", type=int, default=2048,
                        help="for whole: positions one job may hold, the prompt and the answer together; the front's --context, "
                             "which the pool plans each job's memory by")
    parser.add_argument("--threads", default="6,8",
                        help="for whole, computed by the processor: threads for a product over one position and for a step over several, as two "
                             "numbers; or measured: the device times itself on the first model it holds whole (some seconds; as the machine "
                             "is at that moment), and until then, or if it never holds a whole model, uses 6,8")
    parser.add_argument("--card-weights", default=None,
                        help="for whole on a card: weights kept as bytes (a quarter of the memory, and the fastest where the card maker's product of "
                             "bytes can be called; the default where the card's own kernels are used), floats, or both (for where it cannot)")
    parser.add_argument("--card-separate-steps", action="store_true",
                        help="for whole on a card: none of the card's own kernels (slower; for a card or a PyTorch on which they cannot be made, "
                             "where a model would otherwise not be opened)")
    parser.add_argument("--one-token-a-pass", action="store_true",
                        help="for whole: a job writing alone writes one token with each pass; it does not guess its next tokens from its own "
                             "text to write several (what it writes is the same either way: this is for timing a device, where a pass is to "
                             "be a pass of one position)")
    parser.add_argument("--node", type=int, default=None,
                        help="whole on the processor: the NUMA node (socket) this process and its threads keep to")
    parser.add_argument("--device", default=None, help="for torch and transformers: what computes; for whole: the card that computes it (cuda), where the processor does not")
    parser.add_argument("--dtype", default=None, help="for torch and transformers: the number type it computes in")
    parser.add_argument("--weights", action="append", required=True, help="weights this device may load (repeatable)")
    parser.add_argument("--memory-gib", type=float, default=8.0)
    parser.add_argument("--stay-warm", type=float, default=0.0,
                        help="mlx: seconds after a computation during which the chip is kept from idling")
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--allow-non-loopback", action="store_true")
    parser.add_argument("--join", default=None, metavar="HOST:PORT",
                        help="do not listen: connect out to a meeting point there and answer what comes back")
    parser.add_argument("--local-port", type=int, default=None,
                        help="with --join: also listen on this loopback port, for devices on this machine (given --peer to this one) to hand work to directly")
    parser.add_argument("--machine", default=None,
                        help="the machine this device is a unit of (its host gives it), told to the meeting point")
    parser.add_argument("--credential-file", default=None,
                        help="this machine's credential in the pool (from `fjotur join`): come in by it instead of the shared secret")
    parser.add_argument("--peer", action="append", default=[], metavar="NAME=HOST:PORT",
                        help="a device this one may hand work on to (repeatable)")
    args = parser.parse_args(argv)

    identity = None
    if args.credential_file:  # this machine's own: its units hand work to each other under it too
        import json

        from .members import Credential

        credential = Credential.from_json(json.loads(pathlib.Path(args.credential_file).read_text(encoding="utf-8")))
        if args.machine and args.machine != credential.machine:
            raise SystemExit(f"the credential is {credential.machine}'s, not {args.machine}'s")
        secret, identity = credential.secret.encode(), credential.identity()
    else:
        secret = os.environ.get(SECRET_VARIABLE, "").encode()
    if not secret:
        raise SystemExit(f"{SECRET_VARIABLE} is not set and no --credential-file given; refusing to start without a secret")
    peers = {}
    for item in args.peer:
        name, _, address = item.partition("=")
        host, _, port = address.rpartition(":")
        peers[name] = RemoteAgent(name, host, int(port), secret, caller=args.name)

    agent = DeviceAgent(args.name, _engine(args), int(args.memory_gib * 2**30))
    join = None
    if args.join:
        host, _, port = args.join.rpartition(":")
        join = (host, int(port))
    from . import build

    # How it computes, as started here: what was measured of a process with the same fingerprint still holds.
    started = {key: getattr(args, key, None) for key in ("engine", "threads", "device", "node", "dtype", "memory_gib", "card_weights",
                                                         "card_separate_steps", "one_token_a_pass", "context")}
    if args.whole_models:  # and the model files it computes from, as they are now, with the guessing layer's beside each
        started["files"] = build.files_now(pathlib.Path(args.whole_models) / (weights.replace("/", "--") + ending)
                                           for weights in args.weights for ending in (".npz", ".guessing.npz"))
    fingerprint = build.fingerprint(build.code_of(pathlib.Path(__file__).parent), started, build.this_machine())
    server = AgentServer(
        agent, secret, allowed_weights=args.weights, bind=args.bind, port=args.port, peers=peers,
        allow_non_loopback=args.allow_non_loopback, join=join, machine=args.machine,
        local_port=args.local_port, identity=identity, build=fingerprint,
    )
    print(f"JOINING {args.join}" + (f"; units of this machine reach it at port {server.local_address[1]}" if server.local_address else "")
          if join else f"READY {server.address[1]}", flush=True)

    def say_why_not() -> None:  # each thing that went wrong, once, when it first happens; and joining, once it does
        told, joined = set(), False
        working, ended = False, agent.work_now()[1]
        while True:
            time.sleep(2.0)
            # Whether it works on something, said when that changes: the host tells a model that is answering from one
            # that is idle by it, when it decides what gives way first for memory.
            running, ended_now = agent.work_now()
            now_working, ended = running > 0 or ended_now != ended, ended_now
            if now_working != working:
                working = now_working
                print(f"WORKING {max(running, 1) if working else 0}", flush=True)
            if join and server.joined and not joined:  # its last lines say so, not only what failed before
                print(f"JOINED {args.join}", flush=True)
                told -= {why for why in told if not why.startswith("request: ")}  # failing again after this is said again
            joined = server.joined
            for why in sorted(set(server.join_failures) - told):
                told.add(why)
                print(f"CANNOT JOIN: {why}", flush=True)
            for why in sorted({f"request: {why}" for why in server.failures} - told):
                told.add(why)
                print(f"COULD NOT DO what was asked: {why[9:]}", flush=True)

    threading.Thread(target=say_why_not, daemon=True).start()
    try:
        sys.stdin.read()  # until whoever started us closes it or goes away
        print("STOPPING: standard input has ended" + (f"; attempts to join that failed: {server.join_failures}" if server.join_failures else ""), flush=True)
    finally:
        server.close()


if __name__ == "__main__":
    main()
