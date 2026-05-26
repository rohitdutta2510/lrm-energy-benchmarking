import re


def normalize_choice_text(text):
    """Normalize GPQA option text for robust matching."""
    text = str(text).strip().strip('"').strip("'")
    text = re.sub(r"\s+", " ", text)
    text = text.strip(" .")
    return text.casefold()


def extract_gpqa_option_map(prompt):
    """Extract {A/B/C/D -> option text} from a GPQA prompt."""
    option_pattern = re.compile(
        r"^\(([A-D])\)\s*(.*?)(?=^\([A-D]\)\s*|\Z)",
        re.MULTILINE | re.DOTALL,
    )
    option_map = {}
    for opt, opt_text in option_pattern.findall(str(prompt)):
        option_map[opt.upper()] = opt_text.strip()
    return option_map


def normalize_gold_answer(gold_answer, prompt):
    """
    Normalize GPQA gold labels to option letters A-D.
    Supports both letter labels and full option text in gold answer.
    """
    gold = str(gold_answer).strip()
    if re.fullmatch(r"[A-D]", gold, flags=re.IGNORECASE):
        return gold.upper()

    option_map = extract_gpqa_option_map(prompt)
    gold_norm = normalize_choice_text(gold)

    for opt, opt_text in option_map.items():
        opt_norm = normalize_choice_text(opt_text)
        if gold_norm == opt_norm or gold_norm in opt_norm or opt_norm in gold_norm:
            return opt

    return None


def grade_answer(pred_ans, gold_ans):
    """Return True when predicted GPQA option matches normalized gold option."""
    if pred_ans is None or gold_ans is None:
        return False

    pred = str(pred_ans).strip().upper()
    gold = str(gold_ans).strip().upper()

    if not re.fullmatch(r"[A-D]", pred):
        return False
    if not re.fullmatch(r"[A-D]", gold):
        return False

    return pred == gold
