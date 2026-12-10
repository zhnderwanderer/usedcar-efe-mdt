from pathlib import Path
import hashlib
import json
import subprocess
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RES = ROOT / "results"
REP = ROOT / "reports"
CFG = ROOT / "configs"
MOD = ROOT / "models"
FIG = ROOT / "figures"
SEED = 42

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def dump(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)

def fetch(name, url, checksum):
    dest = DATA / "raw" / name
    if not dest.exists():
        tmp = dest.with_suffix(".tmp")
        subprocess.run(["curl", "-fLsS", "--retry", "3", "--max-time", "240", url, "-o", str(tmp)], check=True)
        if digest(tmp) != checksum:
            raise ValueError(f"{name} 下载校验失败")
        tmp.replace(dest)
    if digest(dest) != checksum:
        raise ValueError(f"{name} 与冻结数据版本不同")
    return dest

def status(stage, message):
    now = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")
    line = f"- {now} **{stage}**　{message}\n"
    with (ROOT / "STATUS.md").open("a") as out:
        out.write(line)
    print(line.strip(), flush=True)

