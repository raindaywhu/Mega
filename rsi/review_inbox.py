"""Read-only review index for the local supervisor. Never pass comment bodies to workers."""

import argparse
import json
import re
import subprocess
import sys

REPO = "raindaywhu/Mega"
ISSUE = f"https://github.com/{REPO}/issues/1"
OWNER = REPO.split("/")[0]
UTC = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")
ACK = re.compile(r"ack=([1-9][0-9]*)@(" + UTC.pattern + r")")


def pending(comments):
    """Match explicit acknowledgements to exact review versions, independent of page order."""
    reviews, acknowledged = {}, set()
    for comment in comments:
        if (comment.get("user") or {}).get("login", "").lower() != OWNER:
            continue
        number, stamp = comment["id"], comment["updated_at"]
        if type(number) is not int or number <= 0 or not UTC.fullmatch(stamp):
            raise ValueError("invalid GitHub comment metadata")
        body = (comment["body"] or "").strip()
        if body.startswith(("[复核]", "[Codex 复核]")):
            reviews[number] = max(reviews.get(number, ""), stamp)
        elif body.startswith("[实测]"):
            for line in body.splitlines():
                match = ACK.fullmatch(line.strip())
                if match and stamp >= match[2]:
                    acknowledged.add((int(match[1]), match[2]))
    return [
        {"review": f"{ISSUE}#issuecomment-{number}", "marker": f"ack={number}@{stamp}"}
        for number, stamp in sorted(reviews.items())
        if (number, stamp) not in acknowledged
    ]


def fetch():
    # A failing page must never look like an empty inbox. Only the local gh process needs auth.
    result = subprocess.run(
        [
            "gh",
            "api",
            "--hostname",
            "github.com",
            "--paginate",
            f"repos/{REPO}/issues/1/comments?per_page=100",
            "--jq",
            ".[] | @json",
        ],
        capture_output=True,
        encoding="utf-8",
        timeout=60,
        check=True,
    )
    return [json.loads(line) for line in result.stdout.splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stdin", action="store_true", help="read a GitHub REST comments array from stdin")
    args = parser.parse_args()
    try:
        comments = json.load(sys.stdin) if args.stdin else fetch()
        if not isinstance(comments, list):
            raise ValueError("expected an array")
        print(json.dumps(pending(comments), indent=2))
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, AttributeError):
        parser.exit(1, "Review check unavailable. Read Mega issue #1 directly and retry later.\n")


if __name__ == "__main__":
    main()
