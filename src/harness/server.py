"""Gateway launcher binding 127.0.0.1:8092 + optional Tailscale TCP forwarders (mirrors :8080)."""

import socket
import subprocess
import threading

import uvicorn

from harness.config import Settings


def _tailscale_ips() -> list[str]:
    ips: list[str] = []
    for cmd in (["tailscale", "ip", "-4"], ["tailscale", "ip", "-6"]):
        try:
            out = subprocess.check_output(cmd, text=True, timeout=1.5).strip()
            for line in out.splitlines():
                ip = line.strip()
                if ip and ip not in ips:
                    ips.append(ip)
        except (OSError, subprocess.SubprocessError):
            continue
    return ips


def _start_tailscale_forwarder(
    target_host: str, target_port: int, listen_port: int
) -> tuple[threading.Event, list[socket.socket]]:
    stop_event = threading.Event()
    sockets: list[socket.socket] = []

    for ip in _tailscale_ips():
        try:
            family = socket.AF_INET6 if ":" in ip else socket.AF_INET
            srv = socket.socket(family, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind((ip, listen_port))
            srv.listen(128)
            srv.settimeout(1.0)
            sockets.append(srv)
        except OSError:
            continue

    def _pipe(src: socket.socket, dst: socket.socket) -> None:
        try:
            while not stop_event.is_set():
                data = src.recv(65536)
                if not data:
                    break
                dst.sendall(data)
        except OSError:
            pass
        finally:
            try:
                dst.shutdown(socket.SHUT_WR)
            except OSError:
                pass

    def _accept_loop(srv: socket.socket) -> None:
        while not stop_event.is_set():
            try:
                client_sock, _ = srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            try:
                upstream_sock = socket.create_connection((target_host, target_port), timeout=5.0)
            except OSError:
                client_sock.close()
                continue
            threading.Thread(
                target=_pipe, args=(client_sock, upstream_sock), daemon=True
            ).start()
            threading.Thread(
                target=_pipe, args=(upstream_sock, client_sock), daemon=True
            ).start()

    for srv in sockets:
        threading.Thread(target=_accept_loop, args=(srv,), daemon=True).start()
    return stop_event, sockets


def main() -> None:
    cfg = Settings()
    stop_event: threading.Event | None = None
    sockets: list[socket.socket] = []
    if cfg.gateway_bind_tailscale and cfg.gateway_host == "127.0.0.1":
        stop_event, sockets = _start_tailscale_forwarder(
            cfg.gateway_host, cfg.gateway_port, cfg.gateway_port
        )
    try:
        uvicorn.run(
            "harness.app:app",
            host=cfg.gateway_host,
            port=cfg.gateway_port,
            log_level="info",
        )
    finally:
        if stop_event is not None:
            stop_event.set()
        for srv in sockets:
            try:
                srv.close()
            except OSError:
                pass


if __name__ == "__main__":
    main()
