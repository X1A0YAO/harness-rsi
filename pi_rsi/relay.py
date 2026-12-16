"""Inside the networkless Pi sandbox: translate loopback HTTP to one Unix socket."""
import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import socket
import subprocess
import sys
import threading


class UnixConnection(http.client.HTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.connect("/broker.sock")


class Relay(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        length = int(self.headers["Content-Length"])
        if not 0 < length <= 16_777_216:
            return self.send_error(413)
        remote = UnixConnection("localhost")
        remote.request("POST", "/chat", self.rfile.read(length))
        response = remote.getresponse()
        body = response.read()
        self.send_response(response.status)
        self.send_header("Content-Type", response.getheader("Content-Type", "application/json"))
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        remote.close()


if __name__ == "__main__":
    settings = Path.home()/".pi"/"agent"
    settings.mkdir(parents=True)
    (settings/"models.json").write_bytes(Path("/locked-provider.json").read_bytes())
    with HTTPServer(("127.0.0.1", 18765), Relay) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        cmd = ["/node", sys.argv[1], "--no-session", "--mode", "json", "--provider", "locked",
               "--model", "frozen", "--print", sys.stdin.read()]
        sys.exit(subprocess.run(cmd, stdin=subprocess.DEVNULL).returncode)
