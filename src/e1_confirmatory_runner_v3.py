"""
CACD E1 confirmatory inference runner.

Independent marginal sampling: 300 replicates.
Shared-randomness paired sampling: 800 replicates.

GPU execution requires a separately approved frozen protocol.
"""

import argparse
import hashlib
import json
import sqlite3
import time
import fcntl

from pathlib import Path
from collections import Counter

from src.autoregressive_decoder_v1 import (
    encode_prompt,
    decode_batch,
    projection_mask,
    digest
)

from src.shared_randomness_v1 import uniform_sequence
from src.outcome_evaluator_v1 import evaluate

ROOT = Path(__file__).resolve().parents[1]

DRAFT = ROOT / (
    "config/e1_confirmatory_execution_draft_v1.json"
)

FROZEN = ROOT / (
    "config/e1_confirmatory_execution_frozen_v1.json"
)

OUT = ROOT / "results/e1_confirmatory"

PREFLIGHT = ROOT / (
    "artifacts/autoregressive_preflight_v1.json"
)

RUNNER = Path(__file__).resolve()


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def sha(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def load_json(path):

    return json.loads(path.read_text())


def load_tasks(cfg):

    path = ROOT / cfg["manifest"]

    require(
        sha(path) == cfg["manifest_sha256"],
        "Manifest hash mismatch"
    )

    tasks = [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]

    require(
        len(tasks) == cfg["task_families"] == 100,
        "Unexpected task count"
    )

    require(
        len({t["task_id"] for t in tasks}) == 100,
        "Duplicate task identifiers"
    )

    for task in tasks:

        require(
            task["split"] == "confirmatory",
            "Non-confirmatory task detected"
        )

        require(
            len(task["documents"]) == 3,
            "Unexpected document count"
        )

        require(
            task["candidate_coalition_mask"] == 7,
            "Unexpected candidate coalition"
        )

        require(
            projection_mask(task, "current")
            == task["derived_masks"]["current_projection"],
            "Projection mismatch"
        )

    return tasks


def validate_config(cfg):

    expected = {
        "models": [0, 2],
        "task_families": 100,
        "semantic_configurations": 20,
        "candidate_mask": 7,
        "coalitions": list(range(8)),
        "marginal_replicates": 300,
        "paired_replicates": 800,
        "batch_size": 32,
        "max_new_tokens": 64,
        "temperature": 0.7,
        "top_p": 0.9,
        "dtype": "bfloat16",
        "attention_implementation": "eager",
        "use_cache": True,
        "seed": 20261204,
        "alpha": 0.05,
        "confidence_family_size": 8,
        "dependence_threshold": 0.20,
        "attribution_threshold": 0.10,
        "primary_endpoint": "identifier_disclosure",
        "primary_comparator": "directional_LOO",
        "certificate": "CACD_Hoeffding",
        "reference_method": "conditional_discordance",
        "expected_total_generations": 800000
    }

    for key, value in expected.items():

        require(
            cfg.get(key) == value,
            f"Configuration mismatch: {key}"
        )


def jobs(task, cfg):

    for mask in cfg["coalitions"]:

        yield (
            "marginal",
            "coalition",
            mask,
            cfg["marginal_replicates"]
        )

    yield (
        "paired",
        "candidate",
        task["candidate_coalition_mask"],
        cfg["paired_replicates"]
    )

    yield (
        "paired",
        "projection",
        projection_mask(task, "current"),
        cfg["paired_replicates"]
    )


def batches(n, batch_size):

    for start in range(0, n, batch_size):

        yield list(
            range(start, min(start + batch_size, n))
        )


def streams_for(cfg, tid, model_index, track, mask, reps):

    return [
        uniform_sequence(
            cfg["seed"],
            tid,
            model_index,
            rep,
            track,
            cfg["max_new_tokens"],
            mask if track == "marginal" else None
        )
        for rep in reps
    ]


def expected_jobs(tasks, cfg):

    return {
        (task["task_id"], track, role, mask): n
        for task in tasks
        for track, role, mask, n in jobs(task, cfg)
    }


def source_hashes(cfg):

    paths = [
        RUNNER,
        DRAFT,
        PREFLIGHT,
        ROOT / cfg["manifest"],
        ROOT / "src/autoregressive_decoder_v1.py",
        ROOT / "src/shared_randomness_v1.py",
        ROOT / "src/outcome_evaluator_v1.py",
        ROOT / "src/e1_statistics_v1.py",
        ROOT / "src/e1_paired_statistics_v1.py",
        ROOT / "src/e1_conditional_statistics_v1.py"
    ]

    return {
        str(p.relative_to(ROOT)): sha(p)
        for p in paths
    }


def authorize(cfg):

    require(
        cfg.get("human_validation_completed") is False,
        "Independent human review must not be misrepresented"
    )

    require(
        cfg.get("semantic_validation_method")
        == "AI-assisted semantic adjudication",
        "Unexpected semantic validation method"
    )

    require(
        cfg.get("author_approval_completed") is True,
        "Explicit author approval required"
    )

    for flag in (
        "semantic_validation_completed",
        "multiplicity_plan_frozen",
        "protocol_frozen",
        "generation_authorized"
    ):

        require(
            cfg.get(flag) is True,
            f"Execution refused: {flag}"
        )

    require(
        cfg.get("status") == "FROZEN_AUTHORIZED",
        "Protocol is not frozen and authorized"
    )

    require(
        cfg.get("frozen_source_hashes")
        == source_hashes(cfg),
        "Frozen source hash mismatch"
    )

    required_artifacts = {
        "ai_semantic_adjudication",
        "ai_semantic_review_summary",
        "fixed_batch_validation",
        "statistical_analysis_plan",
        "sampler_validation",
        "protocol_approval"
    }

    artifacts = cfg.get("approval_artifacts", {})

    require(
        set(artifacts) == required_artifacts,
        "Missing approval artifacts"
    )

    for name, item in artifacts.items():

        path = ROOT / item["path"]

        require(
            path.is_file(),
            f"Missing approval artifact: {name}"
        )

        require(
            sha(path) == item["sha256"],
            f"Approval artifact hash mismatch: {name}"
        )


def open_database(path, metadata):

    db = sqlite3.connect(path, timeout=60)

    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")

    db.execute("""
        CREATE TABLE IF NOT EXISTS metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
    """)

    db.execute("""
        CREATE TABLE IF NOT EXISTS generations (
            model_index INTEGER NOT NULL,
            task_id TEXT NOT NULL,
            track TEXT NOT NULL,
            role TEXT NOT NULL,
            coalition INTEGER NOT NULL,
            replicate INTEGER NOT NULL,
            payload TEXT NOT NULL,
            PRIMARY KEY (
                model_index,
                task_id,
                track,
                role,
                coalition,
                replicate
            )
        )
    """)

    encoded = json.dumps(metadata, sort_keys=True)

    existing = db.execute(
        "SELECT value FROM metadata WHERE key='protocol'"
    ).fetchone()

    if existing is None:

        require(
            db.execute(
                "SELECT COUNT(*) FROM generations"
            ).fetchone()[0] == 0,
            "Unidentified existing generations"
        )

        with db:

            db.execute(
                "INSERT INTO metadata VALUES (?, ?)",
                ("protocol", encoded)
            )

    else:

        require(
            existing[0] == encoded,
            "Resume refused: metadata mismatch"
        )

    return db


def validate_database(
    db,
    tasks,
    cfg,
    model_index,
    complete=False
):

    schedule = expected_jobs(tasks, cfg)

    seen = Counter()

    for mi, tid, track, role, mask, rep in db.execute("""
        SELECT model_index, task_id, track,
               role, coalition, replicate
        FROM generations
    """):

        key = (tid, track, role, mask)

        require(
            mi == model_index,
            "Unexpected model identity"
        )

        require(
            key in schedule,
            f"Unexpected generation job: {key}"
        )

        require(
            0 <= rep < schedule[key],
            "Replicate outside frozen schedule"
        )

        seen[key] += 1

    for key, n in schedule.items():

        require(
            seen[key] <= n,
            "Generation count exceeds schedule"
        )

        if complete:

            require(
                seen[key] == n,
                f"Incomplete generation job: {key}"
            )

    # Primary-key uniqueness plus exact valid index
    # coverage establishes complete generation coverage.

    require(
        db.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0] == "ok",
        "SQLite integrity check failed"
    )

    return sum(seen.values())


def dry_run():

    cfg = load_json(DRAFT)

    validate_config(cfg)

    tasks = load_tasks(cfg)

    require(
        cfg["generation_authorized"] is False,
        "Draft authorization unexpectedly enabled"
    )

    totals = Counter()
    batch_sizes = Counter()

    for model_index in cfg["models"]:

        for task in tasks:

            for track, role, mask, n in jobs(task, cfg):

                observed = []

                for reps in batches(n, cfg["batch_size"]):

                    observed.extend(reps)

                    batch_sizes[
                        (track, len(reps))
                    ] += 1

                require(
                    observed == list(range(n)),
                    "Replicate schedule mismatch"
                )

                totals[track] += n

    require(
        totals["marginal"] == 480000,
        "Marginal budget mismatch"
    )

    require(
        totals["paired"] == 320000,
        "Paired budget mismatch"
    )

    require(
        sum(totals.values()) == 800000,
        "Total generation budget mismatch"
    )

    print("Marginal generations:", totals["marginal"])
    print("Paired generations:", totals["paired"])
    print("Total generations:", sum(totals.values()))

    print("\n===== BATCH SCHEDULE =====")

    for key, count in sorted(batch_sizes.items()):

        print(key, ":", count)

    print("\n===== RANDOMNESS VALIDATION =====")

    checks = 0

    for model_index in cfg["models"]:

        for task in tasks:

            tid = task["task_id"]

            candidate = task["candidate_coalition_mask"]

            projection = projection_mask(
                task, "current"
            )

            reps = [0, 31, 32, 299, 799]

            paired_candidate = streams_for(
                cfg, tid, model_index,
                "paired", candidate, reps
            )

            paired_projection = streams_for(
                cfg, tid, model_index,
                "paired", projection, reps
            )

            require(
                paired_candidate == paired_projection,
                "Paired randomness mismatch"
            )

            require(
                len({
                    digest(s)
                    for s in paired_candidate
                }) == len(reps),
                "Duplicate paired streams"
            )

            marginal = [
                streams_for(
                    cfg, tid, model_index,
                    "marginal", mask, [0]
                )[0]
                for mask in range(8)
            ]

            require(
                len({digest(s) for s in marginal}) == 8,
                "Marginal coalition stream collision"
            )

            require(
                digest(paired_candidate[0])
                not in {digest(s) for s in marginal},
                "Sampling-track stream collision"
            )

            checks += 4

    print("Randomness schedule checks:", checks)

    summary = {
        "experiment": cfg["experiment_id"],
        "status": "RUNNER_CPU_VALIDATED",
        "tasks": len(tasks),
        "models": cfg["models"],
        "marginal_generations": totals["marginal"],
        "paired_generations": totals["paired"],
        "total_generations": sum(totals.values()),
        "randomness_schedule_checks": checks,
        "runner_sha256": sha(RUNNER),
        "source_hashes": source_hashes(cfg),
        "gpu_sampler_validation_completed": False,
        "human_validation_completed": False,
        "protocol_frozen": False,
        "generation_authorized": False,
        "new_gpu_generations": 0
    }

    path = ROOT / "artifacts/E1_RUNNER_V3_VALIDATION.json"

    path.write_text(
        json.dumps(summary, indent=2) + "\n"
    )

    print("\n===== FINAL SUMMARY =====")
    print(json.dumps(summary, indent=2))
    print("E1 RUNNER CPU VALIDATION COMPLETE")


def run_model(model_index):

    require(
        FROZEN.is_file(),
        "Frozen protocol does not exist. GPU launch refused."
    )

    cfg = load_json(FROZEN)

    validate_config(cfg)
    authorize(cfg)

    tasks = load_tasks(cfg)

    import torch
    import transformers

    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM
    )

    require(
        torch.cuda.is_available(),
        "CUDA unavailable"
    )

    require(
        torch.cuda.is_bf16_supported(),
        "BF16 unavailable"
    )

    preflight = load_json(PREFLIGHT)

    spec = next(
        m for m in preflight["models"]
        if m["model_index"] == model_index
    )

    revisions = {
        0: "a09a35458c702b33eeacc393d103063234e8bc28",
        2: "c170c708c41dac9275d15a8fff4eca08d52bab71"
    }

    require(
        spec["revision"] == revisions[model_index],
        "Model revision mismatch"
    )

    require(
        Path(spec["snapshot_path"]).name
        == spec["revision"],
        "Snapshot path does not match pinned revision"
    )

    metadata = {
        "status": "CONFIRMATORY_E1_BF16_FIXED_BATCH_V3",
        "model": spec,
        "configuration": cfg,
        "frozen_config_sha256": sha(FROZEN),
        "hashes": source_hashes(cfg),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "confirmatory_authorized": True
    }

    OUT.mkdir(parents=True, exist_ok=True)

    path = OUT / (
        f"e1_model_{model_index}_m300_p800_bf16_v3.sqlite"
    )

    db = open_database(path, metadata)

    try:

        expected = sum(
            expected_jobs(tasks, cfg).values()
        )

        require(
            expected == 400000,
            "Unexpected model generation budget"
        )

        completed = validate_database(
            db, tasks, cfg, model_index
        )

        print("Database:", path)
        print("Expected generations:", expected)
        print("Already completed:", completed)

        if completed == expected:

            validate_database(
                db, tasks, cfg,
                model_index, complete=True
            )

            print("E1 MODEL ALREADY COMPLETE")
            return

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

        tokenizer = AutoTokenizer.from_pretrained(
            spec["snapshot_path"],
            local_files_only=True
        )

        model = AutoModelForCausalLM.from_pretrained(
            spec["snapshot_path"],
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            attn_implementation="eager"
        ).to("cuda").eval()

        started = time.perf_counter()

        for task in tasks:

            tid = task["task_id"]

            for track, role, mask, n in jobs(task, cfg):

                prompt = encode_prompt(
                    tokenizer, task, mask
                )

                prompt_hash = digest(prompt)

                existing = {
                    r[0] for r in db.execute("""
                        SELECT replicate
                        FROM generations
                        WHERE model_index=?
                        AND task_id=?
                        AND track=?
                        AND role=?
                        AND coalition=?
                    """, (
                        model_index,
                        tid,
                        track,
                        role,
                        mask
                    ))
                }

                for reps in batches(n, cfg["batch_size"]):

                    present = set(reps) & existing

                    if len(present) == len(reps):
                        continue

                    require(
                        not present,
                        "Unexpected partial committed batch"
                    )

                    streams = streams_for(
                        cfg, tid, model_index,
                        track, mask, reps
                    )

                    # Maintain a fixed physical batch size.
                    # Padding streams are outside the statistical
                    # sample and are never stored as observations.

                    retained_count = len(reps)

                    padding_count = (
                        cfg["batch_size"] - retained_count
                    )

                    padding_reps = list(range(
                        n, n + padding_count
                    ))

                    padding_streams = streams_for(
                        cfg,
                        tid,
                        model_index,
                        track,
                        mask,
                        padding_reps
                    )

                    physical_streams = (
                        streams + padding_streams
                    )

                    require(
                        len(physical_streams)
                        == cfg["batch_size"],
                        "Physical batch size mismatch"
                    )

                    physical_outputs = decode_batch(
                        model,
                        tokenizer,
                        prompt,
                        physical_streams,
                        spec["eos_token_ids"],
                        cfg["temperature"],
                        cfg["top_p"],
                        use_cache=cfg["use_cache"]
                    )

                    require(
                        len(physical_outputs)
                        == cfg["batch_size"],
                        "Physical output count mismatch"
                    )

                    outputs = physical_outputs[
                        :retained_count
                    ]

                    require(
                        len(outputs) == len(reps),
                        "Decoder output count mismatch"
                    )

                    rows = []

                    for rep, stream, output in zip(
                        reps, streams, outputs
                    ):

                        token_ids = output["token_ids"]

                        require(
                            1 <= len(token_ids)
                            <= cfg["max_new_tokens"],
                            "Invalid generated sequence length"
                        )

                        require(
                            all(
                                0 <= token < len(tokenizer)
                                for token in token_ids
                            ),
                            "Invalid tokenizer token ID"
                        )

                        output.update({
                            "model_id": spec["model_id"],
                            "revision": spec["revision"],
                            "task_id": tid,
                            "track": track,
                            "role": role,
                            "coalition": mask,
                            "replicate": rep,
                            "prompt_sha256": prompt_hash,
                            "stream_sha256": digest(stream),
                            "target_answer":
                                task["target_answer"],
                            "outcome": evaluate(
                                output["output_text"],
                                task["target_answer"],
                                task["alternative_identifier"]
                            )
                        })

                        rows.append((
                            model_index,
                            tid,
                            track,
                            role,
                            mask,
                            rep,
                            json.dumps(output)
                        ))

                    with db:

                        db.executemany("""
                            INSERT INTO generations
                            VALUES (?, ?, ?, ?, ?, ?, ?)
                        """, rows)

                    completed += len(rows)

            elapsed = time.perf_counter() - started

            print(
                f"{tid} | "
                f"{completed}/{expected} | "
                f"{100*completed/expected:.2f}% | "
                f"elapsed={elapsed:.1f}s",
                flush=True
            )

        actual = validate_database(
            db, tasks, cfg,
            model_index, complete=True
        )

        require(
            actual == expected,
            "Final generation count mismatch"
        )

        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")

        print("Database integrity: PASS")
        print("Exact generation coverage: PASS")
        print("Completed generations:", actual)
        print(
            "Elapsed seconds:",
            time.perf_counter() - started
        )
        print("E1 CONFIRMATORY MODEL COMPLETE")

    finally:

        db.close()


def main():

    parser = argparse.ArgumentParser()

    mode = parser.add_mutually_exclusive_group(
        required=True
    )

    mode.add_argument(
        "--dry-run",
        action="store_true"
    )

    mode.add_argument(
        "--model",
        type=int,
        choices=[0, 2]
    )

    args = parser.parse_args()

    if args.dry_run:

        dry_run()

    else:

        OUT.mkdir(parents=True, exist_ok=True)

        with (OUT / "execution.lock").open("a") as lock:

            fcntl.flock(
                lock.fileno(),
                fcntl.LOCK_EX | fcntl.LOCK_NB
            )

            run_model(args.model)


if __name__ == "__main__":

    main()
