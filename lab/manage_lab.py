"""Gestion du laboratoire isolé (Docker Compose + repli local isolé 127.0.0.1)."""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
from typing import Any

from cyberguard.alerts import AlertManager
from cyberguard.network import NetworkMonitor
from cyberguard.pipeline import PipelineBundle
from cyberguard.web import WebMonitor

from .scenarios import run_network_simulation, run_web_simulation
from .targets.net_target import IsolatedTcpTargetCluster
from .targets.web_target import create_web_target_server

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
COMPOSE_FILE = os.path.join(LAB_DIR, "docker-compose.yml")
DEFAULT_OUTPUT_DIR = os.path.join(LAB_DIR, "output")

_WINDOWS_DOCKER_CANDIDATES: tuple[str, ...] = (
    os.path.expandvars(r"%LOCALAPPDATA%\Programs\DockerDesktop\resources\bin\docker.exe"),
    r"C:\Program Files\Docker\Docker\resources\bin\docker.exe",
)


def _find_docker_bin() -> str | None:
    found = shutil.which("docker")
    if found:
        return found
    for cand in _WINDOWS_DOCKER_CANDIDATES:
        if cand and os.path.isfile(cand):
            return cand
    return None


def _docker_env(docker_bin: str) -> dict[str, str]:
    env = os.environ.copy()
    bin_dir = os.path.dirname(docker_bin)
    if bin_dir and bin_dir not in env.get("PATH", ""):
        env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    return env


def is_docker_available() -> tuple[bool, str]:
    """Vérifie si Docker CLI, Docker Compose et le démon Docker sont disponibles."""
    docker_bin = _find_docker_bin()
    if not docker_bin:
        return False, "Docker n'est pas installé sur cet hôte (commande 'docker' introuvable)."
    try:
        env = _docker_env(docker_bin)
        comp = subprocess.run(
            [docker_bin, "compose", "version"],
            capture_output=True,
            text=True,
            timeout=5,
            env=env,
            check=False,
        )
        if comp.returncode != 0:
            return False, f"Docker détecté mais 'docker compose' indisponible : {comp.stderr.strip()}"

        daemon = subprocess.run(
            [docker_bin, "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=8,
            env=env,
            check=False,
        )
        if daemon.returncode != 0:
            return False, f"{comp.stdout.strip()} (démon Docker arrêté : {daemon.stderr.strip()})"

        return True, f"{comp.stdout.strip()} | Server {daemon.stdout.strip()}"
    except Exception as exc:
        return False, f"Erreur vérification Docker : {exc}"


def _images_built_locally(docker_bin: str) -> bool:
    """Vérifie si les 3 images du laboratoire existent déjà localement (mode hors-ligne)."""
    env = _docker_env(docker_bin)
    try:
        proc = subprocess.run(
            [docker_bin, "compose", "-f", COMPOSE_FILE, "images", "-q"],
            capture_output=True,
            text=True,
            timeout=25,
            env=env,
            check=False,
        )
        ids = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        return proc.returncode == 0 and len(ids) >= 3
    except Exception:
        return False


def docker_lab_action(action: str) -> tuple[bool, str]:
    """Pilote docker compose (up, build, down, ps) sur le réseau interne isolé."""
    docker_bin = _find_docker_bin()
    if not docker_bin:
        return False, "Docker introuvable."

    use_no_build = action == "up" and _images_built_locally(docker_bin)
    cmds = {
        "ps": [docker_bin, "compose", "-f", COMPOSE_FILE, "ps", "-a"],
        "build": [docker_bin, "compose", "-f", COMPOSE_FILE, "build"],
        "up": (
            [docker_bin, "compose", "-f", COMPOSE_FILE, "up", "--no-build", "--abort-on-container-exit"]
            if use_no_build
            else [docker_bin, "compose", "-f", COMPOSE_FILE, "up", "--build", "--abort-on-container-exit"]
        ),
        "down": [docker_bin, "compose", "-f", COMPOSE_FILE, "down", "-v", "--remove-orphans"],
    }
    if action not in cmds:
        raise ValueError(f"Action Docker inconnue : {action}")

    proc = subprocess.run(
        cmds[action],
        capture_output=True,
        text=True,
        timeout=300,
        env=_docker_env(docker_bin),
        check=False,
    )
    output = (proc.stdout + "\n" + proc.stderr).strip()
    return proc.returncode == 0, output


def cleanup_lab_outputs(output_dir: str = DEFAULT_OUTPUT_DIR) -> int:
    """Supprime les fichiers temporaires générés par les simulations."""
    if not os.path.exists(output_dir):
        return 0
    removed = 0
    for name in os.listdir(output_dir):
        if name == ".gitkeep":
            continue
        p = os.path.join(output_dir, name)
        if os.path.isfile(p):
            os.remove(p)
            removed += 1
    return removed


def run_isolated_simulation(
    alert_manager: AlertManager,
    bundle: PipelineBundle | None = None,
    *,
    scenarios: tuple[str, ...] = ("network", "web"),
    output_dir: str = DEFAULT_OUTPUT_DIR,
    notify: bool = False,
    seed: int = 42,
    prefer_docker: bool = True,
) -> dict[str, Any]:
    """Exécute des simulations reproductibles isolées et transmet les événements aux détecteurs."""
    os.makedirs(output_dir, exist_ok=True)
    http_log = os.path.join(output_dir, "sim_http_access.jsonl")
    zeek_path = os.path.join(output_dir, "sim_zeek_conn.log")
    flows_csv = os.path.join(output_dir, "sim_network_flows.csv")

    for old in (http_log, zeek_path, flows_csv):
        if os.path.exists(old):
            os.remove(old)

    docker_ok, docker_msg = is_docker_available()
    mode_used = "local_isolated_127.0.0.1"
    docker_output = ""

    if prefer_docker and docker_ok:
        ok_up, up_out = docker_lab_action("up")
        ok_down, down_out = docker_lab_action("down")
        docker_output = f"--- UP ---\n{up_out}\n--- DOWN ---\n{down_out}"
        if ok_up:
            mode_used = "docker_isolated"
            # Génère les flux synthétiques CICIDS côté hôte si le conteneur léger n'embarque pas pandas
            if "network" in scenarios and not os.path.exists(flows_csv):
                try:
                    from cyberguard.datasets import generate_synthetic_dataset

                    df_sim = generate_synthetic_dataset("cicids", n_total=320, seed=seed)
                    df_sim["simulation"] = True
                    df_sim.to_csv(flows_csv, index=False)
                except Exception:
                    pass

    sim_stats: dict[str, Any] = {}
    if mode_used != "docker_isolated":
        # Cibles éphémères strictement liées à 127.0.0.1 et nettoyées dans finally
        web_srv, _ = create_web_target_server("127.0.0.1", 0, log_file=http_log)
        web_port = web_srv.server_address[1]
        web_thread = threading.Thread(target=web_srv.serve_forever, daemon=True)
        web_thread.start()

        tcp_cluster = IsolatedTcpTargetCluster("127.0.0.1", [0] * 8)
        bound_ports = tcp_cluster.start()
        try:
            if "network" in scenarios:
                sim_stats["network_sim"] = run_network_simulation(
                    "127.0.0.1", bound_ports, output_dir, seed=seed
                )
            if "web" in scenarios:
                sim_stats["web_sim"] = run_web_simulation(f"http://127.0.0.1:{web_port}")
        finally:
            web_srv.shutdown()
            web_srv.server_close()
            tcp_cluster.stop()

    results: dict[str, Any] = {
        "mode": mode_used,
        "docker_available": docker_ok,
        "docker_status": docker_msg,
        "docker_output": docker_output,
        "sim_stats": sim_stats,
        "network_analysis": None,
        "ai_analysis": None,
        "web_analysis": None,
    }

    net_mon = NetworkMonitor(bundle=bundle, alert_manager=alert_manager)
    web_mon = WebMonitor(alert_manager=alert_manager)

    if "network" in scenarios and os.path.exists(zeek_path):
        net_res = net_mon.analyze(zeek_path, origin="simulation", fmt="zeek", notify=notify)
        alert_manager.record_analysis_run(
            origin="simulation",
            source_name="sim_zeek_conn.log",
            events_count=net_res["n_flows"],
            detections_count=net_res["total_detections"],
            engine_used="Regles comportementales reseau (Zeek simule)",
        )
        results["network_analysis"] = net_res

    if "network" in scenarios and bundle is not None and os.path.exists(flows_csv):
        # Évite l'envoi massif (>150 alertes) sur le lot synthétique lors d'un test interactif
        ai_res = net_mon.analyze(flows_csv, origin="simulation", fmt="csv", notify=False)
        alert_manager.record_analysis_run(
            origin="simulation",
            source_name="sim_network_flows.csv",
            events_count=ai_res["n_flows"],
            detections_count=ai_res["total_detections"],
            engine_used="CNN-LSTM + Regles expertes",
        )
        results["ai_analysis"] = ai_res

    if "web" in scenarios and os.path.exists(http_log):
        web_res = web_mon.analyze(http_log, origin="simulation", notify=notify)
        alert_manager.record_analysis_run(
            origin="simulation",
            source_name="sim_http_access.jsonl",
            events_count=web_res["n_requests"],
            detections_count=web_res["total_detections"],
            engine_used="Regles HTTP dediees",
        )
        results["web_analysis"] = web_res

    return results
