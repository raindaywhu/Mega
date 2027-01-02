import json
import subprocess
import sys

import pytest

from rsi import review_inbox as inbox

NOW = "2027-01-02T04:31:40Z"
LATER = "2027-01-02T04:33:33Z"


def entry(number, body, stamp=NOW, owner="raindaywhu"):
    return dict(id=number, body=body, updated_at=stamp, user=dict(login=owner))


def test_review_versions_and_roles():
    comments = [
        entry(3, f"[实测] A\r\nack=1@{NOW}\r\n> ack=2@{NOW}", LATER),
        entry(2, "[Codex 复核] B"),
        entry(1, "[复核] A"),
        entry(4, f"[实测] 其它\nack=2@{NOW}", owner="other"),
        entry(5, "[复核] 其它", owner="other"),
        entry(6, f"[复核] C\nack=2@{NOW}"),
    ]
    assert [r["marker"] for r in inbox.pending(comments)] == [f"ack=2@{NOW}", f"ack=6@{NOW}"]
    comments.append(entry(1, "[复核] 已修订", LATER))
    assert inbox.pending(comments)[0] == {
        "review": "https://github.com/raindaywhu/Mega/issues/1#issuecomment-1",
        "marker": f"ack=1@{LATER}",
    }


def test_local_read_only(monkeypatch, capsys):
    def run(cmd, **kwargs):
        assert cmd[:5] == ["gh", "api", "--hostname", "github.com", "--paginate"]
        assert "repos/raindaywhu/Mega/issues/1/comments?per_page=100" in cmd
        assert kwargs["check"] and not kwargs.get("shell")
        rows = [entry(1, "[复核] secret"), entry(2, "[实测] 结果"), entry(3, "[复核] 复测")]
        return subprocess.CompletedProcess(cmd, 0, "\n".join(map(json.dumps, rows)))

    monkeypatch.setattr(sys, "argv", ["review_inbox.py"])
    monkeypatch.setattr(subprocess, "run", run)
    inbox.main()
    result = capsys.readouterr().out
    assert "secret" not in result and len(json.loads(result)) == 2


def test_fetch_failure_is_not_empty(monkeypatch, capsys):
    def fail():
        raise subprocess.CalledProcessError(1, "gh", stderr="secret")

    monkeypatch.setattr(sys, "argv", ["review_inbox.py"])
    monkeypatch.setattr(inbox, "fetch", fail)
    with pytest.raises(SystemExit) as error:
        inbox.main()
    out = capsys.readouterr()
    assert error.value.code == 1 and not out.out and "secret" not in out.err
