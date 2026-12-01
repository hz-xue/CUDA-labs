"""Build SGEMM specializations and rank validated candidates on the current GPU."""
import argparse
import csv
import itertools
import os
from pathlib import Path
import re
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
BASELINE = (128, 128, 8, 8, 8)
QUICK = [BASELINE, (128, 128, 16, 8, 8), (64, 64, 16, 4, 4)]
DOMAINS = [(32, 64, 128), (32, 64, 128), (8, 16, 32), (4, 8), (4, 8)]


def eligible(config):
    bm, bn, bk, tm, tn = config
    threads = (bm // tm) * (bn // tn)
    return (bm % tm == 0 and bn % tn == 0 and bk % 4 == 0 and tn % 4 == 0
            and 32 <= threads <= 1024 and threads % 32 == 0
            and bm * bk % (4 * threads) == 0 and bk * bn % (4 * threads) == 0)


def build(configs, directory, arch):
    cases = []
    for i, config in enumerate(configs):
        params = ", ".join(map(str, config))
        cases.append(f'case {i}: return measure<{params}>(argc-1, argv+1, "kernel9");')
    source = directory / "kernel9_candidates.cu"
    source.write_text('#include "sgemm_tiled.cuh"\nint main(int argc, char** argv) {\n'
                      'if (argc < 2) return 1;\nswitch (std::stoi(argv[1])) {\n'
                      + '\n'.join(cases) + '\ndefault: return 1;\n}}\n')
    binary = directory / ("kernel9.exe" if os.name == "nt" else "kernel9")
    subprocess.run(["nvcc", "-O3", "-std=c++14", f"-arch={arch}", "-I", str(HERE),
                    str(source), "-o", str(binary)], cwd=directory, check=True)
    return binary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shape", type=int, nargs=3, metavar="DIM", help="M N K")
    parser.add_argument("--arch", default="native", help="nvcc GPU target, e.g. sm_90")
    parser.add_argument("--quick", action="store_true", help="test three reference tiles")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--csv", type=Path, default=Path("autotune_results.csv"))
    args = parser.parse_args()
    dims = [*args.shape, args.warmup, args.repeats, args.rounds]
    if not all(1 <= x <= 16384 for x in dims):
        parser.error("dimensions and timing counts must be in [1, 16384]")
    configs = QUICK if args.quick else [BASELINE] + [
        c for c in itertools.product(*DOMAINS) if c != BASELINE and eligible(c)]
    best = None
    baseline_ms = None
    failed = 0
    print(f"Building {len(configs)} configurations for {args.arch}", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        binary = build(configs, Path(tmp), args.arch)
        with args.csv.open("w", newline="", encoding="utf-8") as out:
            writer = csv.writer(out)
            writer.writerow(["GPU", "M", "N", "K", "BM", "BN", "BK", "TM", "TN",
                             "warmup", "repeats", "rounds", "status", "median_ms", "GFLOPS"])
            for i, config in enumerate(configs):
                run = subprocess.run([str(binary), str(i), *map(str, dims)],
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                text = run.stdout
                match = re.search(r"sampled validation PASS: median=([\d.]+) ms .* GFLOPS=([\d.]+)", text)
                device = re.search(r"kernel9 on (.+?): warmup=", text)
                median = rate = ""
                if run.returncode == 77:
                    status = "resource_skip"
                elif run.returncode or not match:
                    status = "failed"
                    failed += 1
                    print(text, flush=True)
                else:
                    status = "pass"
                    median, rate = map(float, match.groups())
                    if config == BASELINE:
                        baseline_ms = median
                    if best is None or median < best[0]:
                        best = (median, config, rate)
                gpu = device.group(1) if device else ""
                writer.writerow([gpu, *args.shape, *config, *dims[3:], status, median, rate])
                out.flush()
                print(f"[{i+1}/{len(configs)}] {config} {status} {median} ms", flush=True)
    if best is None:
        raise SystemExit("No configuration passed")
    ms, config, rate = best
    print(f"Best BM BN BK TM TN = {config}: {ms} ms, {rate} GFLOPS")
    if baseline_ms and ms:
        print(f"Speedup vs {BASELINE}: {baseline_ms / ms:.3f}x")
    if failed:
        raise SystemExit(f"{failed} candidate(s) failed; see diagnostics above")


if __name__ == "__main__":
    main()
