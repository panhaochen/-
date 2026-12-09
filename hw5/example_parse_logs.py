import argparse
import json

import matplotlib.pyplot as plt


def load_scalar(log_file, scalar_name):
    steps = []
    values = []
    with open(log_file, "r", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            if record["name"] == scalar_name:
                steps.append(record["step"])
                values.append(record["value"])
    return steps, values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_log_file", "-i", required=True)
    parser.add_argument("--scalar_name", "-s", required=True)
    parser.add_argument("--output", "-o", default="scalar_plot.png")
    args = parser.parse_args()

    steps, values = load_scalar(args.input_log_file, args.scalar_name)
    if not steps:
        raise ValueError(f"No scalar named {args.scalar_name!r} was found")

    plt.plot(steps, values)
    plt.xlabel("Step")
    plt.ylabel(args.scalar_name)
    plt.tight_layout()
    plt.savefig(args.output)


if __name__ == "__main__":
    main()
