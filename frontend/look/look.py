"""Every screen of the built page, as a browser on this computer draws it, with made-up data and without a window.

    python frontend/look/look.py <the browser's program: Edge's or Chrome's> <folder for what was seen>

Leaves seen.txt (what is wrong with each screen, by audit.js) and one picture of each screen; compared by eye with those of
another system. It asks nothing of any other computer, and ends with 1 only where a screen was not drawn or its letters
did not come.
"""

import functools
import http.server
import json
import pathlib
import subprocess
import sys
import tempfile
import threading

HERE = pathlib.Path(__file__).resolve().parent
WEB = HERE.parents[1] / "src" / "fjotur" / "web"
WEIGHTS = 4  # of the page's own letters (src/letters.ts)


class Pages(http.server.SimpleHTTPRequestHandler):
    """/web/ is the built page, all else this folder; what look.html found comes back by one POST."""

    def __init__(self, *args, found, **kw):
        self._found = found
        super().__init__(*args, directory=str(HERE), **kw)

    def translate_path(self, path):
        if path.startswith("/web/"):
            self.directory = str(WEB)
            path = path[len("/web"):]
        else:
            self.directory = str(HERE)
        return super().translate_path(path)

    def do_POST(self):
        self._found.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        self.send_response(204)
        self.end_headers()

    def log_message(self, *args):
        pass


def look(browser: str, out: pathlib.Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    found: list[dict] = []
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Pages, found=found))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    address = f"http://127.0.0.1:{server.server_port}/look.html"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:  # (Windows lets go of its files a moment late)
        start = [browser, "--headless=new", f"--user-data-dir={profile}", "--no-first-run", "--disable-background-networking",
                 "--disable-component-update", "--disable-sync", "--disable-gpu", "--hide-scrollbars"]
        running = subprocess.Popen([*start, "--window-size=1300,920", address], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(600):
                if found or running.poll() is not None:
                    break
                threading.Event().wait(1)
        finally:
            running.kill()
            running.wait()
        if not found:
            print("the browser ended, or ten minutes went by, before every screen was looked at")
            return 1
        seen = found[0]["seen"]
        for at, screen in enumerate(seen):
            width = int(screen["name"].split("-")[-2])
            subprocess.run([*start, f"--window-size={max(width, 500)},1000", "--virtual-time-budget=15000", f"--screenshot={out / (screen['name'] + '.png')}",
                            f"{address}?at={at}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120, check=False)
    server.shutdown()
    lines = [found[0]["browser"]]
    for screen in seen:
        lines.append(f"{screen['name']}: {screen['tall']} tall, {screen['faces']} weights")
        lines += [f"    {what}" for what in screen["wrong"]]
    missing = [s["name"] for s in seen if not s["words"] or s["faces"] < WEIGHTS or not (out / f"{s['name']}.png").exists()]
    lines.append(f"{len(seen)} screens" + (f", not as they should be: {', '.join(missing)}" if missing else ", all drawn, with their letters"))
    (out / "seen.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines).encode("ascii", "backslashreplace").decode())  # (a Windows console may have no Chinese)
    return 1 if missing else 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(look(sys.argv[1], pathlib.Path(sys.argv[2])))
