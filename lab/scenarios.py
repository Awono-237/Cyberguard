"""Scénarios reproductibles de simulation réseau et web (environnement isolé uniquement)."""

from __future__ import annotations

import argparse
import os
import socket
import time
import urllib.error
import urllib.request
from typing import Any


def _wait_for_tcp(host: str, port: int, timeout: float = 15.0) -> None:
    """Attend qu'une cible TCP isolée soit prête à accepter des connexions."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=1.0):
                return
        except Exception:
            time.sleep(0.25)


def run_web_simulation(web_url: str) -> dict[str, Any]:
    """Exécute des requêtes web simulées (SQLi, XSS, Traversal, Brute Force, suspect) vers une cible isolée."""
    from urllib.parse import urlsplit

    base = web_url.rstrip("/")
    parsed = urlsplit(base)
    if parsed.hostname:
        _wait_for_tcp(parsed.hostname, parsed.port or 80, timeout=15.0)

    requests_sent = 0
    errors = 0

    def _send(method: str, path: str, ua: str = "CyberGuard-LabSim/1.0", body: bytes | None = None) -> None:
        nonlocal requests_sent, errors
        req = urllib.request.Request(f"{base}{path}", data=body, method=method)
        req.add_header("User-Agent", ua)
        try:
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                _ = resp.read()
            requests_sent += 1
        except urllib.error.HTTPError:
            # 401/403 attendus sur /login et /download
            requests_sent += 1
        except Exception:
            errors += 1

    # Trafic bénin de référence
    _send("GET", "/")
    _send("GET", "/products?id=1")
    # SQL Injection
    _send("GET", "/search?q=%27%20OR%201%3D1--")
    _send("GET", "/search?q=1%20UNION%20SELECT%20user,pass%20FROM%20users")
    # XSS
    _send("GET", "/comment?msg=%3Cscript%3Ealert(1)%3C%2Fscript%3E")
    # Directory Traversal
    _send("GET", "/download?file=../../etc/passwd")
    # Brute Force HTTP (6 essais POST /login)
    for idx in range(6):
        _send("POST", "/login", body=f"user=test&pass=wrong{idx}".encode("utf-8"))
    # Comportements HTTP suspects (scanner + méthode atypique)
    _send("GET", "/products?id=2", ua="sqlmap/1.7")
    _send("TRACE", "/")

    return {"requests_sent": requests_sent, "errors": errors, "target": base}


def run_network_simulation(
    net_host: str,
    net_ports: list[int],
    output_dir: str,
    seed: int = 42,
) -> dict[str, Any]:
    """Exécute des connexions TCP simulées et produit un journal Zeek conn.log représentatif."""
    os.makedirs(output_dir, exist_ok=True)
    zeek_path = os.path.join(output_dir, "sim_zeek_conn.log")

    zeek_lines = [
        "#separator \\x09",
        "#set_separator\t,",
        "#empty_field\t(empty)",
        "#unset_field\t-",
        "#fields\tts\tuid\tid.orig_h\tid.orig_p\tid.resp_h\tid.resp_p\tproto\tservice\tduration\torig_bytes\tresp_bytes\tconn_state\thistory\torig_pkts\tresp_pkts",
    ]

    connections_made = 0
    ts_base = time.time()

    if net_ports:
        _wait_for_tcp(net_host, net_ports[0], timeout=15.0)

    def _tcp_probe(port: int) -> bool:
        nonlocal connections_made
        try:
            with socket.create_connection((net_host, port), timeout=1.5) as s:
                s.settimeout(0.5)
                try:
                    _ = s.recv(64)
                except Exception:
                    pass
            connections_made += 1
            return True
        except Exception:
            return False

    # 1. Scan de ports (sonde de tous les ports de la cible isolée)
    for idx, port in enumerate(net_ports):
        _tcp_probe(port)
        # Mappe les ports représentatifs vers des ports réseau standards dans le journal Zeek de simulation
        repr_port = [21, 22, 80, 443, 445, 3306, 3389, 8080][idx % 8] if port > 10000 else port
        zeek_lines.append(
            f"{ts_base + idx * 0.05:.2f}\tCsimScan{idx}\t10.99.0.50\t{41000 + idx}\t10.99.0.10\t{repr_port}\ttcp\t-\t0.01\t0\t0\tS0\tS\t1\t0"
        )

    # 2. Tentatives répétées d'authentification (Brute Force SSH simulé)
    auth_port = net_ports[1] if len(net_ports) > 1 else net_ports[0]
    for idx in range(6):
        _tcp_probe(auth_port)
        zeek_lines.append(
            f"{ts_base + 1 + idx * 0.1:.2f}\tCsimBF{idx}\t10.99.0.60\t{51000 + idx}\t10.99.0.10\t22\ttcp\tssh\t0.12\t140\t90\tREJ\tSr\t3\t2"
        )

    # 3. Rafale DoS/DDoS simulée
    dos_port = net_ports[2] if len(net_ports) > 2 else net_ports[0]
    for idx in range(10):
        _tcp_probe(dos_port)
    zeek_lines.append(
        f"{ts_base + 3.0:.2f}\tCsimDoS0\t10.99.0.70\t61001\t10.99.0.10\t80\ttcp\thttp\t0.40\t2500000\t1200\tSF\tShADaf\t6000\t12"
    )

    # 4. Comportement réseau anormal lent (connexions très longues à débit quasi nul)
    for idx in range(3):
        zeek_lines.append(
            f"{ts_base + 4 + idx:.2f}\tCsimSlow{idx}\t10.99.0.80\t{62000 + idx}\t10.99.0.10\t80\ttcp\thttp\t75.00\t120\t40\tS1\tSh\t4\t2"
        )

    with open(zeek_path, "w", encoding="utf-8") as f:
        f.write("\n".join(zeek_lines) + "\n")

    # Produit également un lot CICIDS-compatible étiqueté simulation pour tester CNN-LSTM
    flows_csv = os.path.join(output_dir, "sim_network_flows.csv")
    try:
        from cyberguard.datasets import generate_synthetic_dataset

        df_sim = generate_synthetic_dataset("cicids", n_total=320, seed=seed)
        df_sim["simulation"] = True
        df_sim.to_csv(flows_csv, index=False)
    except Exception:
        flows_csv = ""

    return {
        "connections_made": connections_made,
        "zeek_log_path": zeek_path,
        "flows_csv_path": flows_csv,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Exécution des scénarios simulés CyberGuard")
    parser.add_argument("--web-url", default="http://127.0.0.1:8080")
    parser.add_argument("--net-host", default="127.0.0.1")
    parser.add_argument("--net-ports", default="2221,2222,8081,8082,8083,8084,8085,8086")
    parser.add_argument("--output-dir", default="lab/output")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ports = [int(p.strip()) for p in args.net_ports.split(",") if p.strip()]
    net_res = run_network_simulation(args.net_host, ports, args.output_dir, seed=args.seed)
    web_res = run_web_simulation(args.web_url)
    print("Simulation réseau :", net_res)
    print("Simulation web    :", web_res)


if __name__ == "__main__":
    main()
