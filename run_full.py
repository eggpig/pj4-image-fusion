"""Train from course images, using exactly the split distributed with the project."""
import argparse
from pathlib import Path

from src import deep, traditional
from src.data import COUNTS, D, T, Dataset
from src.evaluate import save_metrics
from src.plots import draw
from src.summary import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Parent of both dataset directories")
    parser.add_argument("--out", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--dataset", choices=COUNTS, help="Default: both")
    parser.add_argument("--ids", nargs="+", choices=T + D, default=T + D)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:1 or mps")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for name in [args.dataset] if args.dataset else COUNTS:
        data = Dataset(name, args.data)
        data.write_index(args.out)
        for group, module, kw in [(T, traditional, {}), (D, deep, {"device": args.device})]:
            ids = [m for m in group if m in args.ids]
            if ids:
                for method, scores in module.train(data, args.out, ids, **kw):
                    save_metrics(data, args.out, method, scores)
    if not args.dataset and set(args.ids) == set(T + D):
        summarize(args.out)
        draw(args.out, args.data)


if __name__ == "__main__":
    main()
