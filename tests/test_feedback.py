"""Retry messages at each feedback level."""
from simguard.feedback import render_fail_message, render_researcher_injection

FB = {"pdb_id": "1ABC", "reason": "wrong organism", "query_suggestion": "add the species"}


def test_fail_message_grows_with_level():
    """Higher levels include more of the verifier's feedback."""
    texts = [render_fail_message(level, FB) for level in ("fail_only", "blacklist", "reason", "full")]
    assert "wrong organism" not in texts[0] and "wrong organism" in texts[2]
    assert "add the species" in texts[3] and "add the species" not in texts[2]
