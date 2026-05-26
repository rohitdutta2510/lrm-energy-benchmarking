def normalize_answer(ans):
    """Normalize AIME answer to an integer string when possible."""
    if ans is None:
        return None

    s = str(ans).strip()
    if s == "":
        return None

    # Accept numeric-like strings such as "123", "123.0".
    try:
        val = float(s)
    except ValueError:
        return None

    # AIME answers are integers from 0 to 999.
    if abs(val - int(val)) > 1e-9:
        return None

    iv = int(val)
    if iv < 0 or iv > 999:
        return None

    return str(iv)


def grade_answer(pred_ans, gold_ans):
    """Compare normalized AIME predicted and gold answers."""
    pred = normalize_answer(pred_ans)
    gold = normalize_answer(gold_ans)

    if pred is None or gold is None:
        return False

    return pred == gold
