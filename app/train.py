import argparse

import pandas as pd

from app.data import generate_demo_data
from app.modeling import train_and_save


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and persist churn candidate models.")
    parser.add_argument("--data", type=str, help="Optional CSV matching the documented schema.")
    parser.add_argument("--demo-rows", type=int, default=4000)
    args = parser.parse_args()
    frame = pd.read_csv(args.data) if args.data else generate_demo_data(args.demo_rows)
    _, results = train_and_save(frame)
    for result in results:
        print(
            f"{result.model}: precision={result.precision:.3f} recall={result.recall:.3f} "
            f"f1={result.f1:.3f} pr_auc={result.pr_auc:.3f}"
        )


if __name__ == "__main__":
    main()

