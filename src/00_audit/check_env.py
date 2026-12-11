"""TASK_01-1: 설정과 .env 로딩 확인. 키 값은 출력하지 않는다.

실행: python -m src.00_audit.check_env
"""
import subprocess
import sys

from src.common import ROOT, env_status, load_config


def main() -> int:
    cfg = load_config()
    print(f"python {sys.version.split()[0]}")
    print(f"seed={cfg['seed']} period={cfg['period']['start']}~{cfg['period']['end']} split={cfg['split']['date']}")

    env_file = ROOT / ".env"
    print(f".env exists: {env_file.exists()}")

    ignored = subprocess.run(["git", "check-ignore", "-q", ".env"], cwd=ROOT).returncode == 0
    print(f".env git-ignored: {ignored}")

    status = env_status()
    for k, s in status.items():
        print(f"  {k}: {s}")
    ok = env_file.exists() and ignored and all(s == "set" for s in status.values())
    print("RESULT:", "OK" if ok else "NOT OK")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
