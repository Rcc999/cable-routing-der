#!/usr/bin/env bash
# Fetch the official Franka Emika Panda visual OBJ CAD meshes (Apache-2.0, MuJoCo Menagerie).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/blender/assets/franka_panda"
mkdir -p "$OUT"

BASE="https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/main/franka_emika_panda"
curl -sL "$BASE/panda.xml" -o "$OUT/panda.xml"
curl -sL "$BASE/LICENSE" -o "$OUT/LICENSE"

python3 - "$OUT" "$BASE/assets/" <<'PY'
import concurrent.futures
import pathlib
import sys
import urllib.request
import xml.etree.ElementTree as ET

out = pathlib.Path(sys.argv[1])
base = sys.argv[2]
tree = ET.parse(out / "panda.xml")
files = sorted({
    m.attrib["file"]
    for m in tree.findall(".//asset/mesh")
    if m.attrib.get("file", "").endswith(".obj") and "collision" not in m.attrib["file"]
})

def fetch(fn: str) -> str:
    dst = out / fn
    if not dst.exists():
        urllib.request.urlretrieve(base + fn, dst)
    return fn

with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
    list(ex.map(fetch, files))
print(f"Ready: {len(files)} official Franka Panda visual OBJ meshes in {out}")
PY
