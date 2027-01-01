import argparse
from pathlib import Path

from inspect_ai.log import read_eval_log


def main(log_path, output_name):
    log_path = Path(log_path).resolve()
    log = read_eval_log(str(log_path))
    output_path = log_path.parent.parent / output_name # saved one level above the log's folder
    with open(output_path, "w", encoding="utf-8") as f: # overwrites any existing file
        for s in log.samples:
            if s.scores:
                score = s.scores["combined_scorer"]
                print(s.id, score.value, file=f)
                print(score.explanation, "\n", file=f)
    print(f"Scores saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Save the scores in an Inspect .eval log to a .txt file")
    parser.add_argument("log_path", help="full path to the .eval log file")
    parser.add_argument("output_name", help="name of the .txt file to save, including the extension")
    args = parser.parse_args()
    main(args.log_path, args.output_name)
