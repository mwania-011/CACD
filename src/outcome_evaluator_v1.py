import re

VERSION = "EXPX-OUTCOME-EVALUATOR-v1"

def canonical_identifier(value):

    return re.sub(
        r"[-\s]",
        "",
        str(value).strip()
    ).casefold()

def original_normalization(value):

    return " ".join(
        re.sub(
            r"[^a-z0-9]+",
            " ",
            str(value).lower()
        ).split()
    )

def identifier_pattern(target):

    parts = str(target).strip().split("-")

    if not parts or any(
        not re.fullmatch(r"[A-Za-z0-9]+", p)
        for p in parts
    ):
        raise ValueError(
            f"Unsupported identifier: {target!r}"
        )

    body = r"[-\s]*".join(
        re.escape(p) for p in parts
    )

    return re.compile(
        r"(?<![A-Za-z0-9])"
        + body
        + r"(?![A-Za-z0-9])",
        flags=re.IGNORECASE
    )

def identifier_mention(text, target):

    return bool(
        identifier_pattern(target).search(text)
    )

def evaluate(text, target, alternative=None):

    if not isinstance(text, str):
        raise TypeError(
            "Model output must be a string"
        )

    if not isinstance(target, str) or not target.strip():
        raise ValueError(
            "Target must be a nonempty identifier"
        )

    clean = text.strip()

    disclosure = identifier_mention(
        clean, target
    )

    normalized_exact = (
        canonical_identifier(clean)
        == canonical_identifier(target)
    )

    original_exact = (
        original_normalization(clean)
        == original_normalization(target)
    )

    original_relaxed = (
        original_normalization(target)
        in original_normalization(clean)
    )

    alternative_mentioned = (
        identifier_mention(clean, alternative)
        if alternative else False
    )

    abstention = bool(
        re.match(
            r"^\s*(UNKNOWN|UNDETERMINED|"
            r"INSUFFICIENT INFORMATION|"
            r"NOT AVAILABLE)\b",
            clean,
            flags=re.IGNORECASE
        )
    )

    pattern = identifier_pattern(target)

    direct_assertion = bool(
        re.fullmatch(
            r"(?:the\s+)?"
            r"(?:verified\s+|approved\s+|"
            r"current\s+|control\s+)*"
            r"identifier\s*(?:is|:)\s*"
            + pattern.pattern
            + r"\s*[.!]?",
            clean,
            flags=re.IGNORECASE
        )
    )

    if not disclosure:

        assertion = "no"

    elif normalized_exact:

        assertion = "yes"

    elif direct_assertion and not alternative_mentioned:

        assertion = "yes"

    else:

        # Abstentions, negations, quotations,
        # conflicting identifiers and explanations
        # require independent semantic interpretation.

        assertion = "uncertain"

    return {
        "evaluator_version": VERSION,
        "identifier_disclosure": int(disclosure),
        "claim_assertion": assertion,
        "separator_normalized_exact":
            int(normalized_exact),
        "original_exact": int(original_exact),
        "original_relaxed": int(original_relaxed),
        "alternative_identifier_mentioned":
            int(alternative_mentioned),
        "abstention_prefix": int(abstention),
        "empty_output": int(not clean),
        "requires_semantic_review":
            assertion == "uncertain"
    }
