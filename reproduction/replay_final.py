"""Rebuild the S24 and alternate HVAC submissions and verify their SHA-256."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from train_hvac import read_data

ROOT = Path(__file__).resolve().parent
EXPECTED = {
    "A.csv": "7e7cec31f9f268dc27651e2ccc617776bd44def5dac87d31a150707bdccec150",
    "B.csv": "c24a907c312b765f2e8b294bb13766e874e0c375cce4ff2cfc487e1a46821732",
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "replayed")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "data-manifest.json").read_text())
    data = ROOT / manifest["competition"]
    for name, record in manifest["files"].items():
        if sha256(data / name) != record["sha256"]:
            raise ValueError(f"Official data checksum mismatch: {name}")
    cache = ROOT / "experiments/cache"
    cache.mkdir(parents=True, exist_ok=True)
    train, test = read_data(data)
    train.to_pickle(cache / "train.pkl")
    test.to_pickle(cache / "test.pkl")
    del train, test

    def run(*command):
        subprocess.run(command, cwd=ROOT, check=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir.resolve()) as work:
        stage = Path(work)
        try:
            run(
                "zsh", "experiments/v21_chain_hf.sh", "_r2bn30",
                "p_recal_lead_r2n10_on_r2bn30_test.npy",
                "p_recal_v13design_lead_r2n10_on_r2bn30_test.npy",
                "optimized/v21/submission_v21f_T_noq1_nd_nn10_w50.csv",
                stage, stage / "A.csv",
                "--fan-clf-file test_clf_nn_oct.npz --fan-clf-scale-rest 1",
            )
            run(
                sys.executable, "experiments/v19_fan_recency.py", "--what", "build",
                "--skip", "190", "--base", stage / "A.csv", "--out", stage / "alternate.csv",
            )
            run(
                sys.executable, "experiments/v19_fan_recency.py", "--what", "build",
                "--off-days", "10", "--only", "158", "--base", stage / "alternate.csv",
                "--out", stage / "B.csv",
            )
        except subprocess.CalledProcessError:
            for log in sorted(stage.glob("*.log")):
                print(f"{log.name}\n{log.read_text()[-4000:]}", file=sys.stderr)
            raise
        for name, expected in EXPECTED.items():
            digest = sha256(stage / name)
            if digest != expected:
                raise ValueError(f"Submission checksum mismatch for {name}: {digest}")
        for name, digest in EXPECTED.items():
            target = args.output_dir / name
            (stage / name).replace(target)
            print(f"{target}: {digest}")


if __name__ == "__main__":
    main()
