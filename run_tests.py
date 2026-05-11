"""Run the full test suite; on green, optionally commit and push to git."""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
RESET = "\033[0m"
BOLD = "\033[1m"


def _color(text, color):
    if not sys.stdout.isatty():
        return text
    return f"{color}{text}{RESET}"


def run_tests(extra_args: list[str]) -> int:
    cmd = [sys.executable, "-m", "pytest", "tests"] + extra_args
    print(_color(f"\n>>> {' '.join(cmd)}\n", BOLD))
    return subprocess.call(cmd, cwd=ROOT)


def git_status() -> tuple[bool, str]:
    if not (ROOT / ".git").exists():
        return False, "not a git repo"
    if shutil.which("git") is None:
        return False, "git binary not found"
    out = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
    if not out.strip():
        return False, "no changes to commit"
    return True, out


def current_branch() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, text=True
    ).strip()


def has_remote() -> bool:
    out = subprocess.check_output(["git", "remote"], cwd=ROOT, text=True).strip()
    return bool(out)


def commit_and_push(message: str, push: bool) -> int:
    print(_color("\n>>> git add .", BOLD))
    rc = subprocess.call(["git", "add", "."], cwd=ROOT)
    if rc != 0:
        return rc

    print(_color(f">>> git commit -m {message!r}", BOLD))
    rc = subprocess.call(["git", "commit", "-m", message], cwd=ROOT)
    if rc != 0:
        return rc

    if not push:
        print(_color("commit done; skipping push (--no-push)", YELLOW))
        return 0

    if not has_remote():
        print(_color("no remote configured; skipping push", YELLOW))
        return 0

    branch = current_branch()
    print(_color(f">>> git push origin {branch}", BOLD))
    return subprocess.call(["git", "push", "origin", branch], cwd=ROOT)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-m", "--message", default=None, help="commit message (prompts if omitted)")
    ap.add_argument("--no-push", action="store_true", help="commit only, don't push")
    ap.add_argument("--no-git", action="store_true", help="skip git step entirely")
    ap.add_argument("--yes", "-y", action="store_true", help="skip confirmation prompts")
    ap.add_argument("pytest_args", nargs="*", help="extra args forwarded to pytest")
    args = ap.parse_args()

    rc = run_tests(args.pytest_args)
    if rc != 0:
        print(_color(f"\n[FAIL] tests failed (exit {rc}); aborting git step", RED))
        return rc

    print(_color("\n[PASS] all tests green", GREEN))

    if args.no_git:
        return 0

    has_changes, info = git_status()
    if not has_changes:
        print(_color(f"git: {info}", YELLOW))
        return 0

    print("\nuncommitted changes:")
    print(info)

    if not args.yes:
        ans = input("commit and push these changes? [y/N]: ").strip().lower()
        if ans not in {"y", "yes"}:
            print("skipped")
            return 0

    msg = args.message
    if msg is None:
        msg = input("commit message: ").strip()
        if not msg:
            print(_color("empty commit message; aborting", RED))
            return 1

    return commit_and_push(msg, push=not args.no_push)


if __name__ == "__main__":
    sys.exit(main())
