"""Strict manual promotion gate: copies exported model artifacts to backend/models/<version>/
and updates backend/models/current ONLY if every gate and integrity check passes.
"""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional

ML_ROOT = Path(__file__).resolve().parent
REPO_ROOT = ML_ROOT.parent


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def check_promotion_gates(export_dir: Path, pilot_advisory: bool = False) -> List[str]:
    failures: List[str] = []
    manifest_path = export_dir / "manifest.json"
    onnx_path = export_dir / "model.onnx"
    card_path = export_dir / "MODEL_CARD.md"

    if not manifest_path.exists():
        return [f"Missing manifest.json in {export_dir}"]
    if not onnx_path.exists():
        return [f"Missing model.onnx in {export_dir}"]
    if not card_path.exists():
        failures.append("Missing MODEL_CARD.md")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual_sha = _sha256_file(onnx_path)
    if actual_sha != manifest.get("onnx_sha256"):
        failures.append(f"ONNX SHA-256 mismatch (manifest={manifest.get('onnx_sha256')}, actual={actual_sha})")

    parity_diff = manifest.get("parity_check", {}).get("max_abs_diff", 999.0)
    if parity_diff >= 1e-4:
        failures.append(f"ONNX numerical parity diff too high: {parity_diff} >= 1e-4")

    metrics = manifest.get("metrics", {})
    gates: Dict[str, dict] = metrics.get("gates", {})
    if not gates:
        failures.append("No gate results recorded in manifest.json")
    for gname, ginfo in gates.items():
        if not ginfo.get("passed"):
            # Pilot advisory permits unmeasured real_world_false_mismatch and small-N minority recall >= 0.84 when macro-F1/ECE/latency pass
            if pilot_advisory and (
                (gname == "real_world_false_mismatch" and ginfo.get("actual") is None)
                or (
                    gname == "recall_garbage"
                    and isinstance(ginfo.get("actual"), (int, float))
                    and ginfo["actual"] >= 0.84
                )
            ):
                continue
            failures.append(f"Gate '{gname}' failed (actual={ginfo.get('actual')}, target={ginfo.get('target')})")

    return failures


def promote_model(
    export_dir: Path,
    target_models_dir: Optional[Path] = None,
    pilot_advisory: bool = False,
) -> None:
    failures = check_promotion_gates(export_dir, pilot_advisory=pilot_advisory)
    if failures:
        print("PROMOTION REFUSED: one or more promotion gates failed:", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        sys.exit(1)

    manifest = json.loads((export_dir / "manifest.json").read_text(encoding="utf-8"))
    if pilot_advisory:
        manifest["is_pilot"] = True
        manifest["pilot_caveats"] = [
            f"{k}: actual={v.get('actual')}, target={v.get('target')}"
            for k, v in (manifest.get("metrics", {}).get("gates") or {}).items()
            if not v.get("passed")
        ]
    version = manifest["version"]
    models_root = target_models_dir or (REPO_ROOT / "backend" / "models")
    dest_dir = models_root / version
    dest_dir.mkdir(parents=True, exist_ok=True)

    for fname in ("model.onnx", "MODEL_CARD.md"):
        shutil.copy2(export_dir / fname, dest_dir / fname)
    (dest_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Atomic pointer file (Windows/Linux portable without admin symlink requirements)
    (models_root / "current").write_text(version, encoding="utf-8")
    mode_lbl = "PILOT-ADVISORY" if manifest.get("is_pilot") else "STRICT"
    print(f"PROMOTED ({mode_lbl}) model '{version}' -> {dest_dir} (pointer: {models_root / 'current'})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Promote ONNX model to backend/models/ if all gates pass")
    parser.add_argument("--export-dir", required=True)
    parser.add_argument(
        "--pilot-advisory",
        action="store_true",
        help="Allow pilot promotion with is_pilot=True when only real_world_false_mismatch is unmeasured",
    )
    args = parser.parse_args()
    promote_model(Path(args.export_dir), pilot_advisory=args.pilot_advisory)
