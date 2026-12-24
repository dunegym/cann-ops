#!/usr/bin/env python3
"""Submit ConvTranspose2D editable source files to CANNJudge."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT_DIR = ROOT / "project"
CODE_DIR = PROJECT_DIR / "code"
MANIFEST_PATH = PROJECT_DIR / ".cannjudge-project.json"
SKILLS_SUBMIT_DIR = ROOT.parent / "skills" / "cannjudge-submit"

sys.path.insert(0, str(SKILLS_SUBMIT_DIR))
from cannjudge_cli import CANNJudgeClient, CANNJudgeError, print_submission_result  # noqa: E402


def _normalized_sha256(text: str) -> str:
    return hashlib.sha256(text.replace("\r\n", "\n").encode("utf-8")).hexdigest()


def collect_submission_files(code_dir=CODE_DIR):
    """Verify read-only manifest entries and collect editable source files."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    problem_id = manifest["problem_id"]
    files = []
    for entry in manifest["files"]:
        rel_path = entry["path"]
        file_path = code_dir / rel_path
        if not file_path.is_file():
            raise FileNotFoundError(f"Missing project file: {file_path}")
        raw_text = file_path.read_text(encoding="utf-8-sig")
        norm_text = raw_text.replace("\r\n", "\n")
        if entry.get("editable"):
            if not norm_text.strip():
                raise ValueError(f"Editable file is empty: {rel_path}")
            files.append({"path": rel_path, "content": norm_text})
        else:
            actual_sha = hashlib.sha256(norm_text.encode("utf-8")).hexdigest()
            expected_sha = entry["sha256"]
            raw_sha = hashlib.sha256(file_path.read_bytes()).hexdigest()
            if actual_sha != expected_sha and raw_sha != expected_sha:
                raise ValueError(f"Read-only template file modified: {rel_path}")
    return problem_id, files


def main() -> int:
    parser = argparse.ArgumentParser(description="Submit ConvTranspose2D to CANNJudge")
    parser.add_argument("--dry-run", action="store_true", help="Validate files without submitting")
    parser.add_argument("--no-wait", action="store_true", help="Exit immediately after submit")
    parser.add_argument("--max-wait", type=int, default=300, help="Seconds to wait for result")
    parser.add_argument("--query", metavar="SUBMISSION_ID", help="Query an existing submission ID")
    parser.add_argument("--code-dir", type=Path, default=CODE_DIR,
                        help="Tree to submit instead of project/code (for example work/cand_tinyb/code)")
    args = parser.parse_args()

    client = CANNJudgeClient()
    if not client.load_session():
        print("Error: CANNJudge session not found. Run cannjudge_cli.py login first.", file=sys.stderr)
        return 1

    if args.query:
        result = client.get_submission(args.query)
        print_submission_result(result)
        return 0

    problem_id, files = collect_submission_files(args.code_dir.resolve())
    if args.dry_run:
        summary = {
            "problemId": problem_id,
            "userId": client.user_id,
            "files": [
                {
                    "path": item["path"],
                    "bytes": len(item["content"].encode("utf-8")),
                    "sha256": _normalized_sha256(item["content"]),
                }
                for item in files
            ],
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    payload = {
        "problemId": problem_id,
        "userId": client.user_id,
        "files": files,
    }
    try:
        submission_id = client.submit_payload(payload)
    except Exception as exc:
        print(f"Submit failed: {exc}", file=sys.stderr)
        return 1

    print(f"Submission ID: {submission_id}")
    if args.no_wait:
        return 0

    print("Waiting for evaluation result...")
    try:
        result = client.wait_for_result(submission_id, max_wait=args.max_wait, interval=3)
    except CANNJudgeError as exc:
        print(f"Polling error: {exc}", file=sys.stderr)
        return 1
    print_submission_result(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
