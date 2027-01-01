"""Review synthetic data in the browser.

Usage: python -m envi.review [SCENES_FILE] [--port 8765]
Do not run while data is being generated into the same file.
"""

import argparse
import webbrowser
from pathlib import Path

from envi.review import server, store


def main() -> None:
    parser = argparse.ArgumentParser(prog="envi.review", description=__doc__)
    parser.add_argument("file", nargs="?", type=Path, default=Path("data/synthetic/deepseek-flash/scenes.jsonl"))
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not args.file.exists():
        raise SystemExit(f"no such file: {args.file}")

    httpd = server.create(store.Store(args.file), args.port)
    address = f"http://127.0.0.1:{httpd.server_port}/"
    print(f"{address}  (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        webbrowser.open(address)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
