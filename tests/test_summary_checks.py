"""Checks that the number check cannot see, using sentences from the live app's Barcelona vs Celta de Vigo
summary (2026-12-05), which passed the number and attribution checks."""
import pandas as pd

from matchreport import narrative

FOUND = ["Barcelona won 54% of duels on average and 44% in this match.",
         "Barcelona were caught offside 0 times versus 2.5 on average; Celta de Vigo were caught offside 5 times versus 3.2."]


def result_with(numbers):
    t = pd.DataFrame({"v": numbers})
    empty = pd.DataFrame()
    return {"team_table": t, "shot_quality": empty, "players": empty,
            "meta": {"team": "Barcelona", "opponent": "Celta de Vigo", "date": "2026-12-05", "score": "4-1", "n_base": 15}}


def check(text, numbers=(44, 54, 2.5, 3.2, 5)):
    return narrative.validate(text, result_with(list(numbers)), FOUND)


def test_flags_talk_about_the_data():
    c = check("The team's shots per 90 were not explicitly listed, so the focus shifts to individual contributions.")
    assert c["meta_talk"] and not c["passed"]


def test_flags_a_size_judgement_the_findings_do_not_make():
    c = check("Duels were won at 44%, slightly below the 54% average.")
    assert c["size_words"] == ["slightly"] and not c["passed"]


def test_checks_numbers_written_as_words():
    assert check("Barcelona forced Celta de Vigo offside five times.")["passed"]
    c = check("Barcelona forced Celta de Vigo offside seven times.")
    assert c["unverified"] == ["7 (written as a word)"] and not c["passed"]


def test_one_as_a_pronoun_is_not_a_number():
    assert check("Barcelona won 44% of duels, the one weak spot.")["passed"]


def test_correction_request_explains_each_new_problem():
    c = check("Duels were won at 44%, slightly below the 54% average. The data does not say why.")
    probs = narrative._problems(c)
    assert any("slightly" in p for p in probs) and any("data does not" in p for p in probs)
