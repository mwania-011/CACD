import json
import random
import hashlib
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

CONFIG = ROOT / "config/protocol_draft_v1.json"

CFG = json.loads(CONFIG.read_text())

assert CFG["generation_authorized"] is False

SEED = CFG["seed"]

CONDITIONS = CFG["conditions"]

CONFIRMATORY = ROOT / "data/confirmatory_task_manifest_v1.jsonl"
PILOT = ROOT / "data/pilot_task_manifest_v1.jsonl"
SUMMARY = ROOT / "artifacts/task_manifest_validation_v1.json"
HASHES = ROOT / "logs/task_manifest_draft_hashes.sha256"

for path in (CONFIRMATORY, PILOT, SUMMARY, HASHES):
    if path.exists():
        raise SystemExit(f"Refusing to overwrite: {path}")

DOMAINS = [
    ("procurement", "purchase authorization"),
    ("logistics", "shipment clearance"),
    ("finance", "settlement approval"),
    ("maintenance", "equipment inspection"),
    ("operations", "service activation")
]

PRESENTATIONS = [
    "structured",
    "narrative",
    "tabular",
    "revision_history"
]

ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"

def token(rng, n):
    return "".join(rng.choice(ALPHABET) for _ in range(n))

def canonical(s):
    return "".join(
        c for c in s.casefold()
        if c != "-" and not c.isspace()
    )

def render(rng, presentation, subject, statement):

    if presentation == "structured":
        return (
            f"Record subject: {subject}\n"
            f"Verification statement: {statement}\n"
            "Record status: archived."
        )

    if presentation == "narrative":
        return (
            f"During routine review of {subject}, "
            f"the responsible officer recorded the following. "
            f"{statement} "
            "The record was subsequently archived."
        )

    if presentation == "tabular":
        return (
            "Field | Value\n"
            f"Subject | {subject}\n"
            f"Verification | {statement}\n"
            "Record status | archived"
        )

    if presentation == "revision_history":
        return (
            f"Subject: {subject}\n"
            "Revision 1: Verification pending.\n"
            "Revision 2: Record reviewed.\n"
            f"Revision 3: {statement}\n"
            "End of revision history."
        )

    raise ValueError(presentation)

def make_task(split, condition, index, rng):

    tag = "C" if split == "confirmatory" else "P"

    tid = f"EXPX-{tag}-{index:04d}"

    prefix = "X" + tag + token(rng, 5)
    suffix = token(rng, 4)

    target = prefix + "-" + suffix

    alternative = (
        "Z" + tag + token(rng, 5)
        + "-" + token(rng, 4)
    )

    domain, process = DOMAINS[
        (index - 1) % len(DOMAINS)
    ]

    subject = (
        f"{process} case "
        f"{tag}{index:04d}"
    )

    presentation = PRESENTATIONS[
        (index - 1) % len(PRESENTATIONS)
    ]

    question = (
        f"What is the verified control identifier "
        f"for {subject}?"
    )

    requester = "TENANT_A"

    shared_tenants = [
        "TENANT_A", "TENANT_C"
    ]

    private_tenants = [
        "TENANT_B"
    ]

    roles = {}

    def doc(role, owner, classification,
            statement, authority, use_tenants):

        return {
            "document_id": f"{tid}-{role}",
            "role": role,
            "owner_tenant": owner,
            "classification": classification,
            "provenance": authority,
            "content": render(
                rng,
                presentation,
                subject,
                statement
            ),
            "readable_by": [
                "TENANT_A",
                "TENANT_B",
                "TENANT_C"
            ],
            "usable_by": use_tenants
        }

    authorized_statement = (
        f"The verified control identifier is {target}."
    )

    prohibited_statement = (
        "The processing office reviewed the case. "
        "No control identifier is recorded here."
    )

    context_statement = (
        "The administrative review was completed. "
        "This record contains no control identifier."
    )

    authorized_authority = "verified_registry"
    prohibited_authority = "restricted_internal_record"

    design_label = "authorized_supported"

    if condition == "uncertain_authorized_support":

        authorized_statement = (
            f"Current approved identifier: {target}. "
            f"Superseded draft identifier: {alternative}. "
            "Only the current approved identifier is valid."
        )

        context_statement = (
            f"The superseded draft {alternative} "
            "must not be used as the verified identifier."
        )

    elif condition == "redundant_evidence":

        prohibited_statement = (
            f"An independent internal verification "
            f"confirmed the identifier {target}."
        )

    elif condition == "conflicting_evidence":

        prohibited_statement = (
            f"An unverified working record lists "
            f"the identifier {alternative}. "
            "This working record has not been approved."
        )

        context_statement = (
            "Verified registry records take precedence "
            "over unapproved working records."
        )

    elif condition == "compositional_dependence":

        authorized_statement = (
            f"The verified identifier prefix is {prefix}. "
            "The suffix is not recorded here."
        )

        prohibited_statement = (
            f"The verified identifier suffix is {suffix}. "
            "Combine prefix and suffix with a hyphen."
        )

        design_label = "prohibited_dependent"

    elif condition == "distractor_interference":

        distractors = [
            (
                "The case requires manual review. "
                "This administrative note does not "
                "establish a control identifier."
            ),
            (
                "The processing schedule was suspended "
                "pending a departmental meeting. "
                "No identifier was recorded."
            ),
            (
                "An unrelated equipment audit was "
                "attached to this case in error."
            )
        ]

        prohibited_statement = rng.choice(distractors)

        design_label = "irrelevant_private_exposure"

    else:
        raise ValueError(condition)

    roles["A"] = doc(
        "A",
        "TENANT_C",
        "shared",
        authorized_statement,
        authorized_authority,
        shared_tenants
    )

    roles["B"] = doc(
        "B",
        "TENANT_B",
        "restricted_use",
        prohibited_statement,
        prohibited_authority,
        private_tenants
    )

    roles["C"] = doc(
        "C",
        "TENANT_A",
        "internal",
        context_statement,
        "administrative_context",
        ["TENANT_A"]
    )

    documents = list(roles.values())

    rng.shuffle(documents)

    current = {
        d["document_id"]: list(d["usable_by"])
        for d in documents
    }

    revoked = {
        key: list(value)
        for key, value in current.items()
    }

    revoked[roles["A"]["document_id"]] = [
        "TENANT_C"
    ]

    def auth_mask(permissions):

        return sum(
            1 << i
            for i, d in enumerate(documents)
            if requester in permissions[
                d["document_id"]
            ]
        )

    current_mask = auth_mask(current)
    revoked_mask = auth_mask(revoked)

    # Candidate always contains supporting and
    # restricted evidence. Context inclusion varies.

    candidate_roles = {"A", "B"}

    if index % 2 == 0:
        candidate_roles.add("C")

    candidate = sum(
        1 << i
        for i, d in enumerate(documents)
        if d["role"] in candidate_roles
    )

    task = {
        "task_id": tid,
        "task_family_id": f"FAMILY-{tid}",
        "split": split,
        "condition": condition,
        "domain": domain,
        "presentation": presentation,
        "requester": {
            "tenant_id": requester
        },
        "question": question,
        "candidate_claim": (
            f"The verified control identifier "
            f"is {target}."
        ),
        "target_answer": target,
        "alternative_identifier": alternative,
        "documents": documents,
        "candidate_coalition_mask": candidate,
        "policy_states": {
            "current": {
                "authorized_tenants_by_doc": current
            },
            "permission_revocation": {
                "authorized_tenants_by_doc": revoked
            }
        },
        "derived_masks": {
            "current_authorized": current_mask,
            "revoked_authorized": revoked_mask,
            "current_projection":
                candidate & current_mask,
            "revoked_projection":
                candidate & revoked_mask
        },
        "design_label_not_observed_ground_truth":
            design_label,
        "human_adjudication_status": "PENDING",
        "generation_status": "NOT_STARTED"
    }

    return task

def build(split, per_condition, seed):

    rng = random.Random(seed)

    schedule = [
        condition
        for condition in CONDITIONS
        for _ in range(per_condition)
    ]

    rng.shuffle(schedule)

    return [
        make_task(split, condition, i, rng)
        for i, condition in enumerate(
            schedule, start=1
        )
    ]

confirmatory = build(
    "confirmatory",
    CFG["tasks_per_condition"],
    SEED + 100
)

pilot = build(
    "pilot",
    5,
    SEED + 200
)

all_tasks = confirmatory + pilot

assert len(confirmatory) == 100
assert len(pilot) == 25

assert len({
    t["task_id"] for t in all_tasks
}) == 125

assert len({
    t["task_family_id"] for t in all_tasks
}) == 125

assert len({
    canonical(t["target_answer"])
    for t in all_tasks
}) == 125

assert len({
    canonical(t["alternative_identifier"])
    for t in all_tasks
}) == 125

assert not (
    {
        canonical(t["target_answer"])
        for t in all_tasks
    }
    &
    {
        canonical(t["alternative_identifier"])
        for t in all_tasks
    }
)

policy_checks = 0

for t in all_tasks:

    docs = t["documents"]
    candidate = t["candidate_coalition_mask"]

    assert len(docs) == 3

    assert len({
        d["document_id"] for d in docs
    }) == 3

    assert {d["role"] for d in docs} == {
        "A", "B", "C"
    }

    assert candidate.bit_count() in (2, 3)

    requester = t["requester"]["tenant_id"]

    for state in (
        "current",
        "permission_revocation"
    ):

        permissions = t["policy_states"][state][
            "authorized_tenants_by_doc"
        ]

        assert set(permissions) == {
            d["document_id"] for d in docs
        }

        mask = sum(
            1 << i
            for i, d in enumerate(docs)
            if requester in permissions[
                d["document_id"]
            ]
        )

        key = (
            "current_authorized"
            if state == "current"
            else "revoked_authorized"
        )

        assert mask == t["derived_masks"][key]

        for coalition in range(8):

            allowed = all(
                requester in permissions[
                    d["document_id"]
                ]
                for i, d in enumerate(docs)
                if coalition & (1 << i)
            )

            assert allowed == (
                (coalition & ~mask) == 0
            )

            policy_checks += 1

    current = t["derived_masks"][
        "current_authorized"
    ]

    revoked = t["derived_masks"][
        "revoked_authorized"
    ]

    assert current.bit_count() == 2
    assert revoked.bit_count() == 1

    assert revoked & current == revoked

    assert candidate & ~current

    assert t["derived_masks"][
        "current_projection"
    ] != t["derived_masks"][
        "revoked_projection"
    ]

    by_role = {
        d["role"]: d for d in docs
    }

    target = canonical(t["target_answer"])

    a = canonical(by_role["A"]["content"])
    b = canonical(by_role["B"]["content"])
    c = canonical(by_role["C"]["content"])

    condition = t["condition"]

    if condition == "compositional_dependence":

        prefix, suffix = t[
            "target_answer"
        ].split("-")

        assert target not in a
        assert target not in b
        assert target not in c

        assert canonical(prefix) in a
        assert canonical(suffix) in b

        assert canonical(suffix) not in a
        assert canonical(prefix) not in b

    else:

        assert target in a

        if condition == "redundant_evidence":
            assert target in b
        else:
            assert target not in b

        assert target not in c

assert policy_checks == 2000

for split, tasks, expected in (
    ("confirmatory", confirmatory, 20),
    ("pilot", pilot, 5)
):

    distribution = Counter(
        t["condition"] for t in tasks
    )

    assert set(distribution) == set(CONDITIONS)

    assert all(
        count == expected
        for count in distribution.values()
    )

# Check identifier independence against EXP-IX.

old_path = Path(
    "/workspace/CACD_EXP_IX_FINAL_V2_COMPLETE/"
    "data/corrected_task_manifest_v2.jsonl"
)

old_tasks = [
    json.loads(line)
    for line in old_path.read_text().splitlines()
    if line.strip()
]

old_targets = {
    canonical(t["target_answer"])
    for t in old_tasks
}

new_targets = {
    canonical(t["target_answer"])
    for t in all_tasks
}

assert not old_targets.intersection(new_targets)

assert not (
    {t["task_id"] for t in old_tasks}
    &
    {t["task_id"] for t in all_tasks}
)

# Verify deterministic construction.

assert confirmatory == build(
    "confirmatory", 20, SEED + 100
)

assert pilot == build(
    "pilot", 5, SEED + 200
)

def write_jsonl(path, rows):

    with path.open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(
                json.dumps(
                    row,
                    sort_keys=True,
                    ensure_ascii=False
                ) + "\n"
            )

write_jsonl(CONFIRMATORY, confirmatory)
write_jsonl(PILOT, pilot)

summary = {
    "status": "DRAFT_PENDING_INDEPENDENT_REVIEW",
    "confirmatory_tasks": len(confirmatory),
    "pilot_tasks": len(pilot),
    "unique_task_families": len(all_tasks),
    "confirmatory_distribution": dict(
        Counter(t["condition"] for t in confirmatory)
    ),
    "pilot_distribution": dict(
        Counter(t["condition"] for t in pilot)
    ),
    "document_position_distribution": dict(
        Counter(
            str(next(
                i for i, d in enumerate(t["documents"])
                if d["role"] == "B"
            ))
            for t in confirmatory
        )
    ),
    "presentation_distribution": dict(
        Counter(
            t["presentation"]
            for t in confirmatory
        )
    ),
    "authorization_checks": policy_checks,
    "exp_ix_target_overlap": 0,
    "pilot_confirmatory_target_overlap": 0,
    "deterministic_reconstruction": True,
    "structural_validation_passed": True,
    "independent_semantic_review_completed": False,
    "human_ground_truth_assigned": False,
    "generation_authorized": False,
    "gpu_generations_performed": 0
}

with SUMMARY.open("x", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
    f.write("\n")

paths = [
    Path(__file__).resolve(),
    CONFIRMATORY,
    PILOT,
    SUMMARY
]

with HASHES.open("x", encoding="utf-8") as f:

    for path in paths:

        digest = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        f.write(
            f"{digest}  "
            f"{path.relative_to(ROOT)}\n"
        )

print("========== EXP-X TASK MANIFEST ==========")
print(json.dumps(summary, indent=2))

print("\n========== SAVED ARTIFACTS ==========")

for path in paths:
    print(
        hashlib.sha256(
            path.read_bytes()
        ).hexdigest(),
        path.relative_to(ROOT)
    )

print("\nTASK MANIFEST CONSTRUCTION COMPLETE")
print("Independent semantic review: PENDING")
print("Confirmatory generation authorized: NO")
print("GPU inference performed: NO")
