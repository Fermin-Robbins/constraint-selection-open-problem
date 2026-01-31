import argparse
from . import metrics, policies, benchmarks, control, io

def main():
    p = argparse.ArgumentParser(prog="csop", description="Constraint–Selection Open Problem harness")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("quickstart", help="Show quickstart info")

    rb = sub.add_parser("run-benchmarks", help="Run benchmark suite")
    rb.add_argument("--suite", default="toy_mdps")
    rb.add_argument("--out", default="runs")

    pl = sub.add_parser("plot", help="Plot latest run")
    pl.add_argument("--latest", action="store_true")

    args = p.parse_args()

    if args.cmd == "quickstart":
        print("See README.md. After implementation: csop run-benchmarks --suite toy_mdps")
        return
    if args.cmd == "run-benchmarks":
        benchmarks.run_suite(args.suite, out_dir=args.out)
        return
    if args.cmd == "plot":
        io.plot_latest()
        return

if __name__ == "__main__":
    main()
