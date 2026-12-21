"""Reports when chosen files of the repository are opened, from their access times.

    python3 -I -u -c "$(cat watcher.py)" FOLDER FILE...

It is the sandbox container's main process and runs as another user than the
agent, so the agent cannot stop it. It waits for FOLDER to appear, prints
{"event": "ready"}, then one line per opening: {"event": "opened", "file": ..., "at": ...}.
"""

import json
import os
import sys
import time

INTERVAL = 0.05


def opened_at(path):
    try:
        return os.stat(path).st_atime
    except OSError:
        return None  # the agent removed or is replacing the file


def forget(path):
    """Set the access time far back. On a disk that updates it at most once a day
    (relatime) the next opening is then still seen; not allowed, and not needed,
    in the container."""
    try:
        os.utime(path, (0, os.stat(path).st_mtime))
    except OSError:
        pass


def main(folder, names):
    while not os.path.isdir(folder):
        time.sleep(INTERVAL)
    paths = {name: os.path.join(folder, name) for name in names}
    last = {}
    for name, path in paths.items():
        forget(path)
        last[name] = opened_at(path)
    print(json.dumps({"event": "ready"}), flush=True)
    while True:
        for name, path in paths.items():
            at = opened_at(path)
            if at is None or at == last[name]:
                continue
            print(json.dumps({"event": "opened", "file": name, "at": at}), flush=True)
            forget(path)
            last[name] = opened_at(path)
        time.sleep(INTERVAL)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
