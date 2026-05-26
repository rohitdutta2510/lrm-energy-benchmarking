import re


def extract_boxed_answer(text, dataset):
    text = str(text)
    if dataset == "math500":
        matches = re.findall(r"\\boxed\{(.*)\}", text)
    else:
        matches = re.findall(r"\\boxed\{([^}]*)\}", text)

    if not matches:
        return None

    return matches[-1].strip()


def extract_gpqa_answer(text):
    """Extract GPQA final option letter (A-D) from model output."""
    answer_region = str(text).split("</think>")[-1]

    patterns = [
        r"\\boxed\{\s*\(?\s*([A-D])\s*\)?\s*\}",
        r"\\text\{\s*\(?\s*([A-D])\s*\)?\s*\}?",
        r"\{\s*\(?\s*([A-D])\s*\)?\s*\}?",
        r"\(\s*([A-D])\s*\)",
        r"\bANSWER\s*(?:IS|:|-)\s*\(?\s*([A-D])\s*\)?\b",
        r"\bFINAL\s+ANSWER\s*(?:IS|:|-)\s*\(?\s*([A-D])\s*\)?\b",
        r"\bOPTION\s*([A-D])\b",
    ]

    for pattern in patterns:
        matches = re.findall(pattern, answer_region, flags=re.IGNORECASE)
        if matches:
            return matches[-1].upper()

    # print("Searching Tail")
    tail = answer_region.strip()[-300:]
    m = re.search(r"\(([A-D])\)\s*$|\b([A-D])\s*$", tail, flags=re.IGNORECASE)
    if m:
        return (m.group(1) or m.group(2)).upper()

    return None


def extract_answer(text, dataset):
    """Dataset-aware answer extraction entry point."""
    if dataset in {"gpqa", "gpqaDiamond"}:
        return extract_gpqa_answer(text) or extract_boxed_answer(text, dataset)
    return extract_boxed_answer(text, dataset)


def has_answer(text, dataset):
    """Return True if a parsable final answer exists for the dataset."""
    ans = extract_answer(text, dataset)
    return ans is not None and str(ans).strip() != ""
