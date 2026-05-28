"""DocBrain launcher — interactive menu for running the project."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable

# Background processes we launch, so we can clean up on exit
_children: list[subprocess.Popen] = []

# ANSI colors
G = "\033[92m"   # green (running)
R = "\033[91m"   # red (down)
Y = "\033[93m"   # yellow (warn)
B = "\033[94m"   # blue
DIM = "\033[2m"
BOLD = "\033[1m"
RESET = "\033[0m"


def supports_color() -> bool:
    return sys.stdout.isatty() and os.name != "nt" or os.environ.get("TERM") or os.environ.get("WT_SESSION")


if not supports_color():
    G = R = Y = B = DIM = BOLD = RESET = ""


# ---------- Service detection ----------

def port_open(host: str, port: int, timeout: float = 0.4) -> bool:
    """Cheap check — is anything listening on this port?"""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except (OSError, socket.timeout):
        return False


def ollama_up() -> bool:
    if not port_open("localhost", 11434):
        return False
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=1.5)
        return r.status_code == 200
    except requests.RequestException:
        return False


def redis_up() -> bool:
    return port_open("localhost", 6379)


def api_up() -> bool:
    if not port_open("localhost", 8000):
        return False
    try:
        return requests.get("http://localhost:8000/health", timeout=1.5).status_code == 200
    except requests.RequestException:
        return False


def streamlit_up() -> bool:
    return port_open("localhost", 8501)


def status_dot(running: bool) -> str:
    return f"{G}● UP{RESET}  " if running else f"{R}● DOWN{RESET}"


# ---------- Service launchers ----------

def launch_in_new_window(title: str, cmd: list[str], cwd: Path = ROOT):
    """Open a new terminal window running cmd. Returns immediately."""
    if os.name == "nt":
        # Windows: spawn new PowerShell window
        ps_cmd = f"$Host.UI.RawUI.WindowTitle = '{title}'; " + " ".join(f'"{c}"' for c in cmd)
        subprocess.Popen(
            ["powershell", "-NoExit", "-Command", ps_cmd],
            cwd=cwd,
            creationflags=subprocess.CREATE_NEW_CONSOLE,
        )
    else:
        # macOS/Linux: try common terminals
        for term in [
            ["x-terminal-emulator", "-e"],
            ["gnome-terminal", "--"],
            ["xterm", "-e"],
            ["open", "-a", "Terminal"],
        ]:
            try:
                subprocess.Popen([*term, *cmd], cwd=cwd)
                return
            except FileNotFoundError:
                continue
        # Fallback: just background it
        p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        _children.append(p)


def start_ollama():
    print(f"{B}→ Starting Ollama in new window...{RESET}")
    launch_in_new_window("Ollama Serve", ["ollama", "serve"])
    _wait_until(ollama_up, "Ollama", timeout=15)


def start_redis():
    print(f"{B}→ Starting Redis...{RESET}")
    # Try Memurai first (native Windows), then docker, then WSL
    for attempt in [
        ["memurai"],
        ["docker", "run", "-d", "--name", "docbrain-redis", "-p", "6379:6379", "redis:7-alpine"],
        ["wsl", "-d", "Ubuntu", "--", "sudo", "service", "redis-server", "start"],
    ]:
        try:
            launch_in_new_window("Redis", attempt) if attempt[0] == "memurai" else subprocess.run(attempt, check=True, capture_output=True, text=True)
            _wait_until(redis_up, "Redis", timeout=10)
            return
        except (FileNotFoundError, subprocess.CalledProcessError):
            continue
    print(f"{R}Could not start Redis automatically. Install Memurai, Docker, or WSL.{RESET}")


def start_api():
    print(f"{B}→ Starting FastAPI on http://localhost:8000 ...{RESET}")
    if not os.environ.get("DOCBRAIN_JWT_SECRET"):
        secret = subprocess.check_output([PYTHON, "-c", "import secrets; print(secrets.token_hex(32))"], text=True).strip()
        os.environ["DOCBRAIN_JWT_SECRET"] = secret
        print(f"{DIM}  generated session JWT secret{RESET}")
    launch_in_new_window(
        "DocBrain API",
        [PYTHON, "-m", "uvicorn", "src.api:app", "--reload", "--port", "8000"],
    )
    if _wait_until(api_up, "API", timeout=20):
        webbrowser.open("http://localhost:8000/docs")


def start_worker():
    print(f"{B}→ Starting RQ worker...{RESET}")
    if not redis_up():
        print(f"{Y}  Redis not running — start Redis first (option 5){RESET}")
        return
    launch_in_new_window(
        "DocBrain Worker",
        [PYTHON, "-m", "rq", "worker", "docbrain", "--url", "redis://localhost:6379/0"],
    )


def start_dashboard():
    print(f"{B}→ Starting Streamlit dashboard on http://localhost:8501 ...{RESET}")
    env_note = ""
    if api_up():
        os.environ["DOCBRAIN_API_URL"] = "http://localhost:8000"
        env_note = f" (API mode — auth required)"
    else:
        env_note = f" (direct mode — no API)"
    print(f"{DIM}  {env_note}{RESET}")

    launch_in_new_window(
        "DocBrain Dashboard",
        [PYTHON, "-m", "streamlit", "run", "dashboard/app.py"],
    )
    if _wait_until(streamlit_up, "Dashboard", timeout=20):
        webbrowser.open("http://localhost:8501")


# ---------- Task runners ----------

def run_tests():
    print(f"\n{BOLD}Running 162 unit tests...{RESET}\n")
    subprocess.call([PYTHON, "-m", "pytest", "tests/", "--tb=short", "-q"], cwd=ROOT)


def run_smoke():
    print(f"\n{BOLD}Running end-to-end smoke test...{RESET}\n")
    subprocess.call([PYTHON, "scripts/smoke_test.py"], cwd=ROOT)


def run_eval():
    print(f"\n{BOLD}Running retrieval + RAG evaluation...{RESET}\n")
    if not ollama_up() and not os.environ.get("OPENAI_API_KEY"):
        print(f"{Y}Neither Ollama nor OPENAI_API_KEY available — eval may skip QA portion.{RESET}\n")
    subprocess.call([PYTHON, "scripts/run_eval.py"], cwd=ROOT)


def index_samples():
    print(f"\n{BOLD}Indexing sample documents...{RESET}\n")
    subprocess.call([PYTHON, "scripts/index_samples.py"], cwd=ROOT)


def open_docs():
    if not api_up():
        print(f"{Y}API not running. Start it first (option 6).{RESET}")
        return
    webbrowser.open("http://localhost:8000/docs")
    print(f"{G}Opened http://localhost:8000/docs in browser.{RESET}")


def open_dashboard_url():
    if not streamlit_up():
        print(f"{Y}Dashboard not running. Start it first (option 8).{RESET}")
        return
    webbrowser.open("http://localhost:8501")
    print(f"{G}Opened http://localhost:8501 in browser.{RESET}")


# ---------- Helpers ----------

def _wait_until(check_fn, name: str, timeout: int = 15) -> bool:
    print(f"{DIM}  waiting for {name}...{RESET}", end="", flush=True)
    for _ in range(timeout * 2):
        if check_fn():
            print(f" {G}up{RESET}")
            return True
        print(".", end="", flush=True)
        time.sleep(0.5)
    print(f" {R}timeout{RESET}")
    return False


def header():
    os.system("cls" if os.name == "nt" else "clear")
    print(f"{BOLD}{B}╔══════════════════════════════════════════════════════════╗{RESET}")
    print(f"{BOLD}{B}║  DocBrain                                                ║{RESET}")
    print(f"{BOLD}{B}╚══════════════════════════════════════════════════════════╝{RESET}")
    print()
    print(f"{BOLD}Services{RESET}")
    print(f"  Ollama       {status_dot(ollama_up())}{DIM}localhost:11434{RESET}")
    print(f"  Redis        {status_dot(redis_up())}{DIM}localhost:6379{RESET}")
    print(f"  FastAPI      {status_dot(api_up())}{DIM}localhost:8000{RESET}")
    print(f"  Streamlit    {status_dot(streamlit_up())}{DIM}localhost:8501{RESET}")
    print()


def menu():
    print(f"{BOLD}What to do?{RESET}")
    print(f"  {BOLD}Run / verify{RESET}")
    print(f"   1.  Run unit tests        {DIM}(162 tests, ~10s){RESET}")
    print(f"   2.  Run smoke test        {DIM}(end-to-end against real samples){RESET}")
    print(f"   3.  Run eval              {DIM}(retrieval + RAG metrics){RESET}")
    print(f"   4.  Index sample docs     {DIM}(populate chroma_db/){RESET}")
    print()
    print(f"  {BOLD}Services{RESET}")
    print(f"   5.  Start Ollama")
    print(f"   6.  Start Redis")
    print(f"   7.  Start FastAPI         {DIM}(opens Swagger UI in browser){RESET}")
    print(f"   8.  Start RQ worker       {DIM}(needs Redis){RESET}")
    print(f"   9.  Start Streamlit       {DIM}(opens dashboard in browser){RESET}")
    print()
    print(f"  {BOLD}Browser{RESET}")
    print(f"  10.  Open Swagger          {DIM}(/docs on API){RESET}")
    print(f"  11.  Open dashboard")
    print()
    print(f"  {BOLD}Lint{RESET}")
    print(f"  12.  Lint + format check   {DIM}(ruff + black, pre-push gate){RESET}")
    print()
    print(f"   0.  Quit")
    print()


ACTIONS = {
    "1": run_tests,
    "2": run_smoke,
    "3": run_eval,
    "4": index_samples,
    "5": start_ollama,
    "6": start_redis,
    "7": start_api,
    "8": start_worker,
    "9": start_dashboard,
    "10": open_docs,
    "11": open_dashboard_url,
    "12": lambda: subprocess.call(
        [PYTHON, "-c", "import subprocess, sys; "
         "rc1 = subprocess.call(['ruff', 'check', 'src/', 'tests/', 'dashboard/']); "
         "rc2 = subprocess.call(['black', '--check', 'src/', 'tests/', 'dashboard/']); "
         "sys.exit(rc1 or rc2)"],
        cwd=ROOT,
    ),
}


def main():
    try:
        while True:
            header()
            menu()
            choice = input(f"{BOLD}> {RESET}").strip()
            if choice in {"0", "q", "quit", "exit"}:
                break
            action = ACTIONS.get(choice)
            if not action:
                print(f"{R}Unknown option: {choice}{RESET}")
                input(f"{DIM}press enter to continue{RESET}")
                continue
            action()
            input(f"\n{DIM}press enter to return to menu{RESET}")
    except KeyboardInterrupt:
        print()
    finally:
        for p in _children:
            if p.poll() is None:
                p.terminate()


if __name__ == "__main__":
    main()