"""Compare the Windows EX Pet JP-Extra runtime and JP-Lite. Python 3.10+, stdlib only."""
import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import time
from pathlib import Path

TEXTS = [
    "おはようございます。",
    "おかえりなさい。今日はどんな一日でしたか？",
    "雨がやんだら、駅の近くの喫茶店でコーヒーを飲みながら、明日の予定を決めましょう。",
]
FIELDS = ("bert_s", "wall_s", "audio_s", "rtf", "voice_peak_mb")


def packed_values(folder):
    count = 0
    for row in (folder / "index.txt").read_text(encoding="ascii").splitlines():
        if row.startswith("EXPET_Q4V1 "):
            continue
        name, _, out, channels, kernel, *_ = row.split()
        if not name.endswith(".position"):
            count += int(out) * int(channels) * max(1, int(kernel))
    return count


def measure(folder, binaries, text, role=None, voice=None):
    env = os.environ.copy()
    env.pop("EX_PET_LORA", None)
    if role:
        env["EX_PET_LORA"] = str(role)
    if voice:
        # A saved JP-Lite executable can share the current runtime's Qt DLLs.
        env["PATH"] = str(binaries) + os.pathsep + env.get("PATH", "")
    start = time.perf_counter()
    phones = subprocess.run([binaries / "frontend.exe"], input=text.encode(), cwd=folder,
                            stdout=subprocess.PIPE, check=True, timeout=30, env=env).stdout
    result = subprocess.run([voice or binaries / "voice.exe", "8", "1.0", "4321"], input=phones,
                            cwd=folder, capture_output=True, check=True, timeout=120, env=env)
    wall = time.perf_counter() - start
    pcm = result.stdout
    if not pcm or len(pcm) % 2 or not any(pcm):
        raise ValueError("No valid PCM")
    audio = len(pcm) / 88200
    log = result.stderr.decode("ascii", "replace")
    bert = float(re.search(r"bert ([\d.e+-]+) s,", log)[1])
    peak = max(map(float, re.findall(r"peak ([\d.]+) MB", log)))
    return dict(zip(FIELDS, (bert, wall, audio, wall / audio, peak)),
                pcm=hashlib.sha256(pcm).hexdigest(),
                phones=hashlib.sha256(phones).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="EX Pet installation with bin/ and voice/")
    parser.add_argument("role", type=Path, help="Corresponding JP-Lite voice.safetensors")
    parser.add_argument("--runtime", type=Path, default=Path(__file__).resolve().parents[1] / "runtime")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--previous-voice", type=Path,
                        help="Old JP-Lite voice.exe to test against the same weights and check PCM parity")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    old, new = args.baseline.resolve(), args.runtime.resolve()
    configs = {"baseline": (old / "voice", old / "bin", None, None),
               "lite": (new, new, args.role.resolve(), None)}
    if args.previous_voice:
        configs["previous"] = (new, new, args.role.resolve(), args.previous_voice.resolve())
    report = {"texts": TEXTS, "threads": 8, "seed": 4321, "systems": {}, "pairs": []}
    for key, (path, exe, role, voice) in configs.items():
        env = os.environ.copy()
        env["PATH"] = str(exe) + os.pathsep + env.get("PATH", "")
        cpu = subprocess.check_output([voice or exe / "voice.exe", "--cpu"], cwd=path,
                                      env=env, timeout=10).decode().strip()
        report["systems"][key] = dict(cpu=cpu, packed_values=packed_values(path),
                                      model_bytes=(path / "model.bin").stat().st_size,
                                      role_bytes=role.stat().st_size if role else 0)
        measure(path, exe, "おかえり。", role, voice)
    for repeat in range(args.repeats):
        for i, text in enumerate(TEXTS):
            pair = {"repeat": repeat + 1, "text": i + 1}
            order = list(configs)
            shift = (repeat + i) % len(order)
            order = order[shift:] + order[:shift]
            for key in order:
                path, exe, role, voice = configs[key]
                pair[key] = measure(path, exe, text, role, voice)
            if len({pair[key]["phones"] for key in configs}) != 1:
                raise ValueError("Different frontend output")
            if args.previous_voice and pair["previous"]["pcm"] != pair["lite"]["pcm"]:
                raise ValueError(f"JP-Lite PCM changed for text {i+1} on repeat {repeat+1}")
            report["pairs"].append(pair)
    for key in configs:
        rows = [p[key] for p in report["pairs"]]
        report["systems"][key]["median"] = {
            f: statistics.median(r[f] for r in rows) for f in FIELDS}
        report["systems"][key]["max_voice_peak_mb"] = max(r["voice_peak_mb"] for r in rows)
    print(json.dumps(report, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
