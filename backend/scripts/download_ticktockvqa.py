import argparse
import subprocess
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "datasets" / "ticktockvqa"
BASE_URL = "https://huggingface.co/datasets/jaeha-choi/TickTockVQA/resolve/main"
TRAIN_FILES = [
    "train-00000-of-00005.parquet",
    "train-00001-of-00005.parquet",
    "train-00002-of-00005.parquet",
    "train-00003-of-00005.parquet",
    "train-00004-of-00005.parquet",
]


def download_file(filename: str, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / filename
    subprocess.run(
        [
            "curl",
            "-L",
            "--fail",
            "--continue-at",
            "-",
            "-o",
            str(destination),
            f"{BASE_URL}/{filename}",
        ],
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--only-small", action="store_true")
    args = parser.parse_args()

    files = [TRAIN_FILES[-1]] if args.only_small else TRAIN_FILES
    for filename in files:
        download_file(filename, args.output_dir)
    print(f"TickTockVQA сохранён в {args.output_dir}")


if __name__ == "__main__":
    main()
