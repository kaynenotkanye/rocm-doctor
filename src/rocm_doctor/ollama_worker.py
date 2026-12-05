"""One fixed-loopback request. The parent enforces wall-clock and output limits."""
from http.client import HTTPConnection
import sys


def main():
    path, payload = sys.argv[1:]
    conn = HTTPConnection("127.0.0.1", 11434)
    try:
        conn.request("POST" if payload else "GET", "/api/" + path, payload or None,
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            sys.exit(f"HTTP {response.status}")
        while chunk := response.read(65536):
            sys.stdout.buffer.write(chunk)
    finally:
        conn.close()


if __name__ == "__main__":
    try:
        main()
    except OSError as exc:
        sys.exit(str(exc))
