"""Build the demo's 3D body from the BodyParts3D meshes packed by human-atlas.

    python scripts/build_anatomy_3d.py <human-atlas checkout>

Reads ``public/models`` of github.com/ashemag/human-atlas at the pinned commit and
writes ``frontend/assets/anatomy-3d/body.json`` and ``body.bin``: one merged mesh per
canonical organ (the organ map's fourteen ids) plus the skin as context, and nothing
else of the 2,234 source meshes. The browser only slices the buffer; every choice of
which anatomical part stands for which organ is made here, in ``ORGANS``.

Geometry: BodyParts3D, (c) The Database Center for Life Science, CC BY 4.0,
simplified and packed by human-atlas (code MIT). Standard library only.
"""

from __future__ import annotations

import argparse
from array import array
import json
from pathlib import Path
import re
import subprocess
import sys

PINNED_COMMIT = "1c38bf35c254a891200d3cedecfd57abebe83d8d"
OUT_DIR = Path(__file__).resolve().parents[1] / "frontend" / "assets" / "anatomy-3d"

BRAIN_CAVITIES = re.compile(r"^(Third ventricle|Fourth ventricle|Interventricular foramen|(Left|Right) lateral ventricle)$")
MAIN_ARTERIES = re.compile(r"aorta$|^Brachiocephalic artery$|^(Left|Right) (common carotid|subclavian|axillary|brachial"
                           r"|common iliac|external iliac|femoral) artery$")
MARROW_BONES = re.compile(r"vertebra$|^Sacrum$|^(Left|Right) hip bone$|sternum|^(Left|Right) .*\brib$|^(Left|Right) femur$", re.I)
LARGE_MUSCLES = re.compile(r"gluteus maximus|rectus femoris|vastus|pectoralis major", re.I)


def _is(system: str, pattern: str):
    rx = re.compile(pattern, re.I)
    return lambda part: part["system"] == system and bool(rx.search(part["name"]))


# Canonical organ -> which source parts draw it, and what a reader must know when the drawing is a stand-in.
ORGANS: dict[str, tuple] = {
    "heart": (lambda p: p["system"] == "cardiac" and not BRAIN_CAVITIES.search(p["name"]), None),
    "blood_vessels": (lambda p: (p["system"] == "arterial" and bool(MAIN_ARTERIES.search(p["name"])))
                      or (p["system"] == "venous" and p["name"].lower().endswith("vena cava")),
                      "drawn as the aorta, the main arteries and the venae cavae"),
    "lungs": (_is("respiratory", r"bronch|trachea"), "the lungs are not in this model; drawn as the airways"),
    "kidneys": (lambda p: p["system"] == "urinary", "drawn with the ureters and the bladder"),
    "liver": (_is("digestive", r"liver|hepatic|cystic duct|gallbladder"),
              "most of the liver is not in this model; drawn as its caudate lobe and bile ducts"),
    "pancreas": (lambda p: p["name"] == "Pancreas", None),
    "stomach": (lambda p: p["name"] == "Stomach", None),
    "intestines": (_is("digestive", r"duoden|jejun|ileum|colon|rectum|appendix"), None),
    "thyroid": (lambda p: False, "not in this model"),
    "adrenal_glands": (_is("endocrine", r"adrenal gland$"), None),
    "bone_marrow": (lambda p: p["system"] == "skeletal" and bool(MARROW_BONES.search(p["name"])),
                    "drawn as the bones that hold red marrow: spine, ribs, sternum, pelvis and thigh bones"),
    "spleen": (lambda p: p["name"] == "Spleen", None),
    "brain": (lambda p: p["system"] == "nervous" and not re.search(r"nerve|ganglion|spinal", p["name"], re.I), None),
    "skeletal_muscle": (lambda p: p["system"] == "muscular" and bool(LARGE_MUSCLES.search(p["name"])),
                        "drawn as the large muscles of the chest, buttocks and thighs"),
}
CONTEXT = {"skin": lambda p: p["name"] == "Skin"}


def _commit(checkout: Path) -> str:
    return subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"], check=True, capture_output=True,
                          text=True).stdout.strip()


def _merge(parts: list[dict], chunks: list[bytes]) -> tuple[array, array, array]:
    positions, normals, indices = array("f"), array("h"), array("I")
    for part in parts:
        data, base = chunks[part["chunk"]], len(positions) // 3
        n = part["vertexCount"] * 3
        positions.frombytes(data[part["positions"]:part["positions"] + n * 4])
        normals.frombytes(data[part["normals"]:part["normals"] + n * 2])
        own = array("I")
        own.frombytes(data[part["indices"]:part["indices"] + part["indexCount"] * 4])
        indices.extend(i + base for i in own)
    return positions, normals, indices


def _bounds(parts: list[dict]) -> list[list[float]]:
    return [[round(min(p["bounds"][0][k] for p in parts), 4) for k in range(3)],
            [round(max(p["bounds"][1][k] for p in parts), 4) for k in range(3)]]


def build(checkout: Path, out_dir: Path = OUT_DIR) -> dict:
    commit = _commit(checkout)
    if commit != PINNED_COMMIT:
        raise SystemExit(f"{checkout} is at {commit}, not the pinned {PINNED_COMMIT}")
    models = checkout / "public" / "models"
    atlas = json.loads((models / "atlas.json").read_text(encoding="utf-8"))
    chunks = []
    for chunk in atlas["chunks"]:
        data = (models / Path(chunk["url"]).name).read_bytes()
        if len(data) != chunk["bytes"]:
            raise SystemExit(f"{chunk['url']} is incomplete")
        chunks.append(data)

    body, meshes, missing = bytearray(), [], []

    def put(values: array) -> int:
        while len(body) % 4:
            body.append(0)
        offset = len(body)
        body.extend(values.tobytes())
        return offset

    wanted = [(organ, "organ", rule, note) for organ, (rule, note) in ORGANS.items()]
    wanted += [(name, "context", rule, None) for name, rule in CONTEXT.items()]
    for mesh_id, kind, rule, note in wanted:
        parts = [p for p in atlas["parts"] if rule(p)]
        if not parts:
            missing.append({"id": mesh_id, "note": note})
            continue
        positions, normals, indices = _merge(parts, chunks)
        bounds = _bounds(parts)
        meshes.append({"id": mesh_id, "kind": kind, "note": note,
                       "parts": sorted({p["name"] for p in parts}),
                       "vertex_count": len(positions) // 3, "index_count": len(indices),
                       "positions": put(positions), "normals": put(normals), "indices": put(indices),
                       "bounds": bounds, "center": [round((a + b) / 2, 4) for a, b in zip(*bounds)]})

    manifest = {
        "schema": "oslian.anatomy-3d.v1",
        "frame": {"units": "metres", "up": "+y", "front": "+z", "patient_left": "+x"},
        "source": {"geometry": "BodyParts3D 4.0, adult male", "licence": "CC BY 4.0",
                   "credit": "BodyParts3D, (c) The Database Center for Life Science, CC BY 4.0",
                   "packed_by": "github.com/ashemag/human-atlas (code MIT)", "commit": commit},
        "buffer": "body.bin", "bytes": len(body),
        "meshes": meshes, "missing": missing,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "body.bin").write_bytes(bytes(body))
    (out_dir / "body.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkout", type=Path, help="a human-atlas checkout at the pinned commit")
    result = build(parser.parse_args().checkout)
    print(f"{len(result['meshes'])} meshes, {result['bytes'] / 1e6:.1f} MB; missing: "
          f"{', '.join(m['id'] for m in result['missing']) or 'none'}", file=sys.stderr)
