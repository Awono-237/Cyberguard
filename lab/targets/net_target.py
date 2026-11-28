"""Cible TCP multi-ports isolée pour simulations réseau contrôlées CyberGuard."""

from __future__ import annotations

import argparse
import socket
import threading


class IsolatedTcpTargetCluster:
    """Ouvre plusieurs sockets TCP d'écoute isolés pour simuler scans, brute force et rafales."""

    def __init__(self, host: str = "127.0.0.1", ports: list[int] | None = None) -> None:
        self.host = host
        self.requested_ports = ports or [0] * 8
        self._sockets: list[socket.socket] = []
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self.bound_ports: list[int] = []
        self.connection_counts: dict[int, int] = {}
        self._lock = threading.Lock()

    def start(self) -> list[int]:
        for p in self.requested_ports:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind((self.host, p))
            srv.listen(32)
            srv.settimeout(0.3)
            actual_port = srv.getsockname()[1]
            self._sockets.append(srv)
            self.bound_ports.append(actual_port)
            self.connection_counts[actual_port] = 0
            t = threading.Thread(target=self._accept_loop, args=(srv, actual_port), daemon=True)
            t.start()
            self._threads.append(t)
        return list(self.bound_ports)

    def _accept_loop(self, srv: socket.socket, port: int) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = srv.accept()
                with conn:
                    with self._lock:
                        self.connection_counts[port] += 1
                    conn.sendall(b"CYBERGUARD-LAB-TARGET\r\n")
            except TimeoutError:
                continue
            except OSError:
                break

    def stop(self) -> None:
        self._stop.set()
        for srv in self._sockets:
            try:
                srv.close()
            except OSError:
                pass
        for t in self._threads:
            t.join(timeout=1.0)
        self._sockets.clear()
        self._threads.clear()


def main() -> None:
    parser = argparse.ArgumentParser(description="Cible TCP isolée du laboratoire CyberGuard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--ports", default="2221,2222,8081,8082,8083,8084,8085,8086")
    args = parser.parse_args()
    ports = [int(p.strip()) for p in args.ports.split(",") if p.strip()]
    cluster = IsolatedTcpTargetCluster(args.host, ports)
    cluster.start()
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        cluster.stop()


if __name__ == "__main__":
    main()
