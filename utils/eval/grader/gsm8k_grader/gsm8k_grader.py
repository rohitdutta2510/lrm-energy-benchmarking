
import re

def normalize_answer(ans):
    """
    Normalize GSM8K answers for comparison.
    Handles currency symbols, LaTeX units, percent signs, number formatting, etc.
    """
    if ans is None:
        return None

    s = str(ans).strip()

    # Remove LaTeX \text{...} and variants (may be incomplete like "\text{ hours")
    s = re.sub(r'\\text\s*\{[^}]*\}?', '', s)

    # Remove currency symbols: \$, $, £, €, and LaTeX variants
    s = re.sub(r'\\?\$', '', s)
    s = re.sub(r'[£€]', '', s)

    # Remove percent sign and LaTeX percent
    s = re.sub(r'\\?%', '', s)

    # Remove LaTeX spacing commands: \\, \,, \!, \;, \:, \quad, etc.
    s = re.sub(r'\\[,!;:\s]', '', s)
    s = re.sub(r'\\quad', '', s)
    s = re.sub(r'\\\\', '', s)

    # Remove commas from numbers (handles both "1,000" and "1,\!000")
    s = re.sub(r',\\?!?', '', s)

    # Remove trailing .00 or .0 (e.g., "64.00" -> "64")
    s = re.sub(r'\.0+$', '', s)

    # Strip whitespace
    s = s.strip()

    # Handle time format: if answer looks like "X:00" or "X:MM", extract the hour
    time_match = re.match(r'^(-?\d+):(\d{2})$', s)
    if time_match:
        s = time_match.group(1)

    # Remove leading zeros (but keep "0" as "0" and handle negatives)
    if re.match(r'^-?0+\d+$', s):
        s = re.sub(r'^(-?)0+(\d)', r'\1\2', s)

    # Try to convert to float and back for numeric normalization
    try:
        num = float(s)
        if num == int(num):
            s = str(int(num))
    except ValueError:
        pass

    return s


def grade_answer(pred_ans, gold_ans):
    """Compare GSM8K predicted and gold answers after normalization."""
    norm_pred = normalize_answer(pred_ans)
    norm_gold = normalize_answer(gold_ans)

    if norm_pred is None or norm_pred == '':
        return False

    # Try numeric comparison first (handles "5.0" == "5", etc.)
    try:
        return float(norm_pred) == float(norm_gold)
    except ValueError:
        # Fall back to string comparison
        return norm_pred == norm_gold