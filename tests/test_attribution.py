"""The attribution check, on the findings and summary the live app produced for Barcelona vs Real Madrid
(2026-10-25). The number check passed all 66 numbers, yet the summary gave Raphinha's shot numbers to the team."""
from matchreport import narrative

ENTITIES = ["Barcelona", "Real Madrid", "Pedri", "Lamine Yamal", "Raphinha"]
FINDINGS = [
    "Barcelona lost 1-2: they scored 1 from 1.19 xG and conceded 2 from 1.95 xG, so the result was in line with the chances.",
    "Barcelona created 1.19 xG against Real Madrid, versus an average of 3.72 across the 9 same-competition matches before it (-68%).",
    "Barcelona conceded 1.95 xG, versus an average of 0.97 (+101%).",
    "Barcelona completed 8 dribbles versus 14.2 on average.",
    "Pedri (midfielder): assists per 90 rose from an average of 0.14 before to 1.00; tackles per 90 fell from an average of 1.9 before to 0.0.",
    "Raphinha shot more but worse: shots per 90 went from an average of 3.13 before to 6.28, with xG per shot falling from 0.45 to 0.05.",
]
IGNORE = {"90", "60", "2026"}


def test_flags_a_players_numbers_given_to_the_team():
    text = ("The team's shot volume was high but the quality collapsed. Barcelona's shots per 90 were 6.28, more "
            "than double the 3.13 average, yet the xG per shot fell from 0.45 to 0.05, showing a sharp drop in shot quality.")
    problems = narrative.check_attribution(text, FINDINGS, ENTITIES, IGNORE)
    assert {p["number"] for p in problems} == {"6.28", "3.13", "0.45", "0.05"}
    assert all(p["said_about"] == ["Barcelona"] and p["belongs_to"] == ["Raphinha"] for p in problems)


def test_accepts_numbers_with_the_right_owner_and_pronouns():
    text = ("Barcelona created only 1.19 xG, a 68% drop from the 3.72 average. Raphinha's shots per 90 rose to 6.28. "
            "His xG per shot fell to 0.05. Pedri's assists per 90 rose from 0.14 to 1.00.")
    assert narrative.check_attribution(text, FINDINGS, ENTITIES, IGNORE) == []


def test_surname_alone_counts_as_the_player():
    text = "Yamal was quiet, but Raphinha's xG per shot fell from 0.45 to 0.05."
    assert narrative.check_attribution(text, FINDINGS, ENTITIES, IGNORE) == []


def test_a_finding_that_names_nobody_belongs_to_the_team():
    # The live app flagged 7.54 (the regulars' average rating) as a player's, because the regulars finding
    # names no one and a player's finding happened to contain the same number.
    found = FINDINGS + ["The 10 regulars averaged a rating of 6.82 in this match, against an average of 7.54 in the earlier matches.",
                        "Pedri passed less: completed passes per 90 went from 7.54 before to 5.0."]
    text = "Barcelona's ten regulars averaged a rating of 6.82, down from 7.54 in earlier matches."
    assert narrative.check_attribution(text, found, ENTITIES, IGNORE, team="Barcelona") == []


def test_a_failed_summary_is_sent_back_with_its_errors(monkeypatch):
    prompts = []
    drafts = iter(["Barcelona's shots per 90 were 6.28.", "Raphinha's shots per 90 were 6.28."])
    monkeypatch.setattr(narrative, "BACKEND", "openai")
    monkeypatch.setattr(narrative, "build_prompt", lambda r: ("PROMPT", FINDINGS))
    monkeypatch.setattr(narrative, "_call", lambda p: (prompts.append(p), next(drafts))[1])
    monkeypatch.setattr(narrative, "validate", lambda text, r, f: {
        "numbers_found": 1, "unverified": [], "unsupported_terms": [],
        "misattributed": narrative.check_attribution(text, FINDINGS, ENTITIES, IGNORE, team="Barcelona"),
        "passed": not narrative.check_attribution(text, FINDINGS, ENTITIES, IGNORE, team="Barcelona")})
    out = narrative.write({})
    assert out["text"] == "Raphinha's shots per 90 were 6.28." and out["check"]["passed"]
    assert len(out["attempts"]) == 2 and "belongs to Raphinha" in prompts[1]


def test_corrections_stop_after_the_limit(monkeypatch):
    calls = []
    monkeypatch.setattr(narrative, "BACKEND", "openai")
    monkeypatch.setattr(narrative, "build_prompt", lambda r: ("PROMPT", FINDINGS))
    monkeypatch.setattr(narrative, "_call", lambda p: (calls.append(p), "Barcelona's shots per 90 were 6.28.")[1])
    monkeypatch.setattr(narrative, "validate", lambda text, r, f: {
        "numbers_found": 1, "unverified": [], "unsupported_terms": [],
        "misattributed": [{"number": "6.28", "said_about": ["Barcelona"], "belongs_to": ["Raphinha"], "sentence": text}],
        "passed": False})
    out = narrative.write({})
    assert len(calls) == narrative.MAX_CORRECTIONS + 1 and not out["check"]["passed"]
