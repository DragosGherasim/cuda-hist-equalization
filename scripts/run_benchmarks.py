import subprocess
import sys
from pathlib import Path

BIN_PATH = Path("./hist_bench")
DATA_DIR = Path("data")
RESULTS_DIR = Path("results")

SIZES = [1024, 2048, 4096, 8192, 16384]
RUNS_PER_SIZE = 5

CSV_HEADER = (
    "width,height,pixels,cpu_ms,h2d_ms,kernel_ms,d2h_ms,"
    "gpu_total_ms,transfer_pct,speedup_e2e,speedup_kernel,valid"
)


def main():
    variant = sys.argv[1] if len(sys.argv) > 1 else "naive"
    output_csv = RESULTS_DIR / f"results_{variant}.csv"

    if not BIN_PATH.exists():
        raise FileNotFoundError(
            f"Executable '{BIN_PATH}' not found. Run 'make' first."
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    rows = [CSV_HEADER]
    for size in SIZES:
        img_path = DATA_DIR / f"img_{size}.pgm"
        if not img_path.exists():
            raise FileNotFoundError(f"Missing input image: '{img_path}'.")

        for run in range(1, RUNS_PER_SIZE + 1):
            print(f"[{variant}] {size}x{size} - run {run}/{RUNS_PER_SIZE}...", end=" ", flush=True)
            proc = subprocess.run(
                [str(BIN_PATH), str(img_path), "--csv"],
                capture_output=True,
                text=True,
                check=True,
            )
            line = proc.stdout.strip()
            if not line:
                raise RuntimeError(f"Empty output for {img_path} (run {run}).")
            rows.append(line)
            print("done")

    output_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"\nSaved {len(rows) - 1} rows to: {output_csv}")


if __name__ == "__main__":
    main()