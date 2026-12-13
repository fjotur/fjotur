"""A connection that behaves like a slower network: a TCP relay that adds a
fixed delay each way and lets bytes through no faster than a given rate.

Everything that crosses machines here is TCP (TLS inside), so a relay put in
front of a device's port makes every link to that device look like a home
connection: point the peers and the coordinator at the relay instead of the
device. No administrator rights are needed, which is why it is a relay
rather than the operating system's own network shaping.

What it models: one-way delay (half the round trip) and a rate limit, each
direction separately, first in first out. What it does not: jitter, loss,
reordering, or the way a real link's rate changes under load.

    python reference/slow_link.py --listen PORT --to HOST:PORT --round-trip-ms 30 [--up-mbps 20] [--down-mbps 100]

"Up" is the direction from whoever connects to the relay toward the target.
"""

import argparse
import heapq
import socket
import threading
import time

CHUNK = 65536
SPIN = 0.002  # seconds waited out awake at the end of each delay
STEP = 0.003  # longest single sleep before that


class _Pump:
    """Moves bytes one way, each chunk released after the delay and after the
    chunks before it have had their time on the wire."""

    def __init__(self, source, sink, delay_s, bits_per_s, clock, sleep, settings=None):
        self.source, self.sink = source, sink
        self.delay_s, self.bits_per_s = delay_s, bits_per_s
        self.settings = settings  # a callable giving (delay_s, bits_per_s) now, when the link can change
        self.clock, self.sleep = clock, sleep
        self.queue, self.count = [], 0
        self.ready = threading.Condition()
        self.closed = False
        self.wire_free = 0.0

    def due(self, size, now):
        """When a chunk of this size read now comes out the other end."""
        if self.settings:
            self.delay_s, self.bits_per_s = self.settings()
        start = max(now, self.wire_free)
        if self.bits_per_s:
            self.wire_free = start + size * 8 / self.bits_per_s
        else:
            self.wire_free = start
        return self.wire_free + self.delay_s

    def read(self):
        try:
            while True:
                data = self.source.recv(CHUNK)
                if not data:
                    break
                with self.ready:
                    heapq.heappush(self.queue, (self.due(len(data), self.clock()), self.count, data))
                    self.count += 1
                    self.ready.notify()
        except OSError:
            pass
        with self.ready:
            self.closed = True
            self.ready.notify()

    def write(self):
        try:
            while True:
                with self.ready:
                    while not self.queue and not self.closed:
                        self.ready.wait()
                    if not self.queue:
                        break
                    when, _, data = heapq.heappop(self.queue)
                # The system's sleep overshoots, more the longer it is (several
                # milliseconds on a 40 ms sleep here), so sleep to just short of
                # the time in short sleeps and wait out the rest awake.
                while (wait := when - self.clock()) > SPIN:
                    self.sleep(min(wait - SPIN, STEP))
                while self.clock() < when:
                    pass
                self.sink.sendall(data)
        except OSError:
            pass
        try:
            self.sink.shutdown(socket.SHUT_WR)
        except OSError:
            pass


class SlowLink:
    """Listens on a local port and relays each connection to the target
    through two pumps, one per direction."""

    def __init__(self, listen_port, target, round_trip_ms, up_mbps=None, down_mbps=None,
                 clock=time.monotonic, sleep=time.sleep, bind="127.0.0.1"):
        self.target = target
        self.set(round_trip_ms, up_mbps, down_mbps)
        self.clock, self.sleep = clock, sleep
        self.server = socket.create_server((bind, listen_port))
        self.port = self.server.getsockname()[1]
        self.sockets = []
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while True:
            try:
                near, _ = self.server.accept()
            except OSError:
                return
            far = socket.create_connection(self.target)
            for s in (near, far):
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.sockets += [near, far]
            writers = []
            for source, sink, way in ((near, far, "up"), (far, near, "down")):
                pump = _Pump(source, sink, 0.0, None, self.clock, self.sleep,
                             settings=lambda way=way: (self.delay_s, getattr(self, way)))
                threading.Thread(target=pump.read, daemon=True).start()
                writer = threading.Thread(target=pump.write, daemon=True)
                writer.start()
                writers.append(writer)
            # Once both ways are done the two sockets are closed: a relay that kept them would run out of
            # descriptors after a few hundred connections.
            threading.Thread(target=self._close_after, args=(writers, near, far), daemon=True).start()

    def _close_after(self, writers, *sockets):
        for writer in writers:
            writer.join()
        for s in sockets:
            try:
                s.close()
            except OSError:
                pass
            if s in self.sockets:
                self.sockets.remove(s)

    def set(self, round_trip_ms, up_mbps=None, down_mbps=None):
        """Change the link; chunks read from now on see the new figures."""
        self.round_trip_ms = round_trip_ms
        self.delay_s = round_trip_ms / 2000.0
        self.up = up_mbps * 1e6 if up_mbps else None
        self.down = down_mbps * 1e6 if down_mbps else None

    def close(self):
        self.server.close()
        for s in self.sockets:
            try:
                s.close()
            except OSError:
                pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--listen", type=int, required=True)
    parser.add_argument("--to", required=True, metavar="HOST:PORT")
    parser.add_argument("--round-trip-ms", type=float, required=True)
    parser.add_argument("--up-mbps", type=float, default=None)
    parser.add_argument("--down-mbps", type=float, default=None)
    args = parser.parse_args()
    host, _, port = args.to.rpartition(":")
    link = SlowLink(args.listen, (host, int(port)), args.round_trip_ms, args.up_mbps, args.down_mbps)
    print(f"SLOW LINK {link.port} -> {args.to}: round trip {args.round_trip_ms} ms, up {args.up_mbps} Mb/s, "
          f"down {args.down_mbps} Mb/s", flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        link.close()


if __name__ == "__main__":
    main()
