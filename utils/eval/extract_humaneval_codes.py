import argparse
import json
import re
from pathlib import Path
from typing import Iterable, Iterator, List, Optional


CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
START_MARKERS = ("def ", "class ", "import ", "from ", "@")
STOP_MARKERS = ("### ", "## ", "```", "Solution Code", "Explanation")


def iter_strings(value) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from iter_strings(item)


def score_block(block: str) -> tuple:
    stripped = block.strip()
    first_line = next((line.lstrip() for line in stripped.splitlines() if line.strip()), "")
    code_tokens = sum(token in stripped for token in ("def ", "class ", "return ", "import ", "from "))
    return (code_tokens, len(stripped), first_line.startswith(START_MARKERS))


def extract_fenced_code(text: str) -> Optional[str]:
    blocks = [match.group(1).strip() for match in CODE_FENCE_RE.finditer(text)]
    if not blocks:
        return None
    return max(blocks, key=score_block).strip()


def tail_after_think(text: str) -> str:
    marker = "</think>"
    if marker in text:
        return text.rsplit(marker, 1)[-1].strip()
    # print("Fail")
    # return text.strip()
    return "".strip()


def extract_unfenced_code(text: str) -> Optional[str]:
    lines = text.splitlines()
    start_index = None

    for index, line in enumerate(lines):
        stripped = line.lstrip()
        if stripped.startswith(START_MARKERS):
            start_index = index
            break

    if start_index is None:
        return None

    collected: List[str] = []
    saw_code = False

    for line in lines[start_index:]:
        stripped = line.strip()
        if stripped.startswith(STOP_MARKERS) and saw_code:
            break
        if collected and stripped.startswith(START_MARKERS) and not line.startswith((" ", "\t")):
            break
        collected.append(line)
        if stripped:
            saw_code = True

    candidate = "\n".join(collected).strip()
    return candidate or None


def extract_code(text: str) -> str:
    tail = tail_after_think(text)

    fenced = extract_fenced_code(tail)
    if fenced:
        return fenced

    unfenced = extract_unfenced_code(tail)
    if unfenced:
        return unfenced

    return tail


def load_responses(json_path: Path) -> List[str]:
    with json_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return [item for item in iter_strings(data)]


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def process_file(json_path: Path, output_name: str) -> List[dict]:
    responses = load_responses(json_path)
    records = []
    for index, response in enumerate(responses):
        records.append(
            {
                "task_id": f"HumanEval/{index}",
                # "source_file": str(json_path),
                "completion": extract_code(response),
            }
        )

    output_path = json_path.with_name(output_name)
    write_jsonl(output_path, records)
    return records


def find_output_files(root: Path, filename: str) -> List[Path]:
    return sorted(path for path in root.rglob(filename) if path.is_file())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract code snippets from HumEval vLLM outputs.")
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Root directory containing HumEval output_vllm.json files.",
    )
    parser.add_argument(
        "--input-name",
        default="output_vllm.json",
        help="Filename to search for under the root directory.",
    )
    parser.add_argument(
        "--output-name",
        default="extracted_codes.jsonl",
        help="Per-directory JSONL filename to write next to each input file.",
    )
    parser.add_argument(
        "--combined-out",
        type=Path,
        default=None,
        help="Optional path for a combined JSONL file containing all extracted records.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    root = args.root.expanduser().resolve()
    input_files = find_output_files(root, args.input_name)

    if not input_files:
        raise SystemExit(f"No {args.input_name} files found under {root}")

    combined_records = []
    for json_path in input_files:
        combined_records.extend(process_file(json_path, args.output_name))

    if args.combined_out is not None:
        write_jsonl(args.combined_out.expanduser().resolve(), combined_records)

    print(f"Extracted {len(combined_records)} code snippets from {len(input_files)} files")


if __name__ == "__main__":
    main()