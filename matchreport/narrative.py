"""Write the report with a local LLM from code-computed findings, then check every number it used."""
import os
import re

import numpy as np
import pandas as pd
import requests

from matchreport import insights

# Backends, chosen with LLM_BACKEND:
#   "ollama": local model (OLLAMA_HOST, OLLAMA_MODEL)
#   "openai": any OpenAI-compatible API, e.g. Groq's free tier (OPENAI_BASE_URL, OPENAI_API_KEY, OPENAI_MODEL)
#   "none":   skip the prose; the findings are shown on their own
BACKEND = os.environ.get("LLM_BACKEND", "ollama")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.1:8b")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "openai/gpt-oss-20b")


def model_name() -> str:
    return {"ollama": OLLAMA_MODEL, "openai": OPENAI_MODEL}.get(BACKEND, "no model")

SYSTEM = ("You are a football analyst. You will be given findings that were computed from match data. "
          "Rewrite them as a short, readable analysis for fans. Rules: use only the facts and numbers in the "
          "findings; never compute or round new numbers; keep every number exactly as written; do not add "
          "players, positions (forwards, midfield, defence, goalkeeper), tactics, injuries, or context that are not in the findings. "
          "If the findings do not mention a group of players, do not mention it either. Keep every number attached to the same "
          "team or player and the same measure as in the findings: never say a team limited or caused something that the "
          "findings say it suffered, and never describe a defensive statistic as offensive. When a finding compares a player's "
          "average in the earlier matches with this match, keep that framing explicitly (for example: 'his rating fell from "
          "an average of 7.50 in the earlier matches to 5.51'), never just 'from 7.50 to 5.51'. Mention only the "
          "statistics the findings mention for each player. Where a finding offers an "
          "interpretation, you may keep it, phrased as what the numbers suggest. Write every number as digits, never as a "
          "word ('5 times', not 'five times'). Never describe a change as slight, modest, marginal, sharp, dramatic, "
          "or similar unless the findings use that word; give the numbers instead. Never mention the findings, the "
          "data, these instructions, or what is missing from them: write only about the match. "
          "No bullet points, no headings.")


def build_prompt(result: dict) -> tuple:
    meta = result["meta"]
    found = insights.findings(result)
    if meta.get("mode") == "periods":
        head = (f"Comparison of two periods for {meta['team']}: {meta['focus_label']} ({meta['n_focus']} matches) "
                f"against {meta['base_label']} ({meta['n_base']} matches). All team figures are averages per match; "
                f"player figures are per 90 minutes. Always name which period a number belongs to.")
    else:
        head = (f"Match: {meta['team']} vs {meta['opponent']} ({meta['venue']}), {meta['date']}, "
                f"result {meta['result']} {meta['score']}. Baseline: {meta['baseline_label']}.")
    body = "\n".join(f"- {s}" for s in found)
    has_players = bool(insights.player_findings(result))
    if has_players and not meta.get("has_shots", True):   # no team shot data: no team shots paragraph
        task = ("Write 2 paragraphs, about 180 words in total. Paragraph 1: the team-level picture. "
                "Paragraph 2: the players named in the findings. Start with the most important point, not with the score.")
        if meta.get("mode") == "periods":
            task = ("Write 2 paragraphs, about 200 words in total. Paragraph 1: results, chances created and conceded, "
                    "and finishing. Paragraph 2: the players named in the findings. Start with the most important "
                    "difference between the two periods.")
    elif has_players:
        task = ("Write 3 paragraphs, about 200 words in total. Paragraph 1: the team-level picture. "
                "Paragraph 2: shots, volume versus quality, using only team-level shot findings; if the findings give shot "
                "numbers only for a player, discuss them under that player's name in paragraph 3, never as the team's. "
                "Paragraph 3: the players named in the findings. "
                "Start with the most important point, not with the score.")
        if meta.get("mode") == "periods":
            task = ("Write 3 paragraphs, about 220 words in total. Paragraph 1: results and the team-level picture. "
                    "Paragraph 2: chances created and conceded, and finishing. Paragraph 3: the players named in the "
                    "findings. Start with the most important difference between the two periods.")
    else:
        task = ("Write 2 paragraphs, about 150 words in total. Paragraph 1: the team-level picture. "
                "Paragraph 2: shots, volume versus quality. There are no player-level findings, so do not discuss "
                "individual players, positions, or lines of the team. Start with the most important point, not with the score.")
    return f"{head}\n\nFINDINGS:\n{body}\n\n{task}", found


def _numbers_in(text: str) -> set:
    return set(re.findall(r"\d+(?:\.\d+)?", text.replace(",", "")))


def allowed_numbers(result: dict, found: list) -> set:
    """Every number in the computed tables (in a few rounding forms) plus every number in the findings."""
    vals = set()
    def add(v):
        try:
            f = float(v)
        except (TypeError, ValueError):
            return
        if pd.isna(f) or not np.isfinite(f):
            return
        for s in (f"{f:.2f}", f"{f:.1f}", f"{f:.0f}", str(int(f)) if f == int(f) else None):
            if s is not None:
                vals.add(s.lstrip("-"))
    for df in (result["team_table"], result["shot_quality"], result["players"]):
        for v in df.apply(pd.to_numeric, errors="coerce").values.ravel():
            add(v)
    meta = result["meta"]
    for part in (meta.get("score") or "").split("-"):      # a period comparison has no single score
        add(part)
    add(meta["n_base"])
    add(meta.get("n_focus"))
    for s in found:
        vals |= _numbers_in(s)
    return vals


POSITION_WORDS = re.compile(r"\b(forwards?|strikers?|wingers?|midfield(?:ers?)?|defenders?|defen[cs]e|back ?line|"
                            r"full-?backs?|centre-?backs?|center-?backs?|goalkeepers?|keepers?)\b", re.I)


def _name_forms(name: str) -> set:
    """A name and its last word (so 'Lamine Yamal' also matches 'Yamal')."""
    name = str(name).strip()
    forms = {name}
    last = name.split()[-1] if name.split() else ""
    if len(last) >= 3:
        forms.add(last)
    return forms


def _mentions(text: str, entities: list) -> set:
    return {e for e in entities if any(re.search(rf"(?<!\w){re.escape(f)}(?!\w)", text) for f in _name_forms(e))}


def check_attribution(text: str, found: list, entities: list, ignore=frozenset(), team: str = None) -> list:
    """A number can exist in the data and still be pinned on the wrong team or player. For each sentence of
    the summary, every number taken from the findings must come from a finding about a team or player that the
    sentence names (a sentence that names nobody, such as 'His rating fell...', inherits the previous one's).
    A finding that names nobody (such as 'The 10 regulars averaged...') is about the team.
    Returns the sentences that break this."""
    owners = {}                                   # number -> teams or players whose findings contain it
    for f in found:
        who = _mentions(f, entities) or ({team} if team else set())
        for n in _numbers_in(f):
            owners.setdefault(n, set()).update(who)
    problems, current = [], set()
    for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text.strip()):
        named = _mentions(sentence, entities)
        current = named or current
        for n in re.findall(r"\d+(?:\.\d+)?", sentence.replace(",", "")):
            own = owners.get(n)
            if n in ignore or not own or not current or own & current:
                continue
            problems.append({"number": n, "said_about": sorted(current), "belongs_to": sorted(own),
                             "sentence": sentence})
    return problems


NUMBER_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty".split())}
NUMBER_WORD_RE = re.compile(r"\b(" + "|".join(NUMBER_WORDS) + r")\b(?!-)", re.I)
SIZE_WORDS = re.compile(r"\b(slight(?:ly)?|modest(?:ly)?|marginal(?:ly)?|sharp(?:ly)?|dramatic(?:ally)?|"
                        r"huge|massive(?:ly)?|significant(?:ly)?|substantial(?:ly)?|considerabl[ey])\b", re.I)
META_TALK = re.compile(r"\b(not (?:explicitly )?(?:listed|provided|given|available|mentioned|included)|"
                       r"the findings|the data (?:does|do)n't|the data (?:does|do) not|no data (?:on|for))\b", re.I)


def _spelled_numbers(text: str) -> list:
    """'five times' is a claim too: return number words as digits, except 'one' used as a pronoun ('the one')."""
    out = []
    for m in NUMBER_WORD_RE.finditer(text):
        w = m.group(1).lower()
        if w == "one" and re.search(r"\b(the|this|that|each|every|no|any)\s+$", text[:m.start()], re.I):
            continue
        out.append(NUMBER_WORDS[w])
    return out


def validate(text: str, result: dict, found: list) -> dict:
    """Three checks: every number exists in the data; each number from the findings sits with the team or
    player it belongs to; and no position or line-of-the-team claim appears unless the findings talk about it."""
    nums = re.findall(r"\d+(?:\.\d+)?", text.replace(",", ""))
    ok = allowed_numbers(result, found)
    meta = result["meta"]
    year = (meta.get("date") or "")[:4]
    ignore = {year, "90", "60"}
    unverified = [n for n in nums if n not in ok and n not in ignore]
    spelled = _spelled_numbers(text)
    unverified += [f"{n} (written as a word)" for n in spelled if n not in ok and n not in ignore]
    entities = [e for e in (meta.get("team"), meta.get("opponent")) if e]
    players = result.get("players")
    if players is not None and "player" in getattr(players, "columns", []):
        entities += [p for p in players["player"].dropna().astype(str).unique() if p not in entities]
    misattributed = check_attribution(text, found, entities, ignore, team=meta.get("team"))
    joined = " ".join(found)
    allowed_words = {w.lower() for w in POSITION_WORDS.findall(joined)}
    unsupported = sorted({w.lower() for w in POSITION_WORDS.findall(text)} - allowed_words)
    allowed_size = {w.lower() for w in SIZE_WORDS.findall(joined)}
    size_words = sorted({w.lower() for w in SIZE_WORDS.findall(text)} - allowed_size)
    meta_talk = sorted({m.group(0) for m in META_TALK.finditer(text)})
    return {"numbers_found": len(nums) + len(spelled), "unverified": unverified, "misattributed": misattributed,
            "unsupported_terms": unsupported, "size_words": size_words, "meta_talk": meta_talk,
            "passed": not (unverified or unsupported or misattributed or size_words or meta_talk)}


def _call(prompt: str) -> str:
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    try:
        if BACKEND == "ollama":
            r = requests.post(f"{OLLAMA_HOST}/api/chat", timeout=300,
                              json={"model": OLLAMA_MODEL, "stream": False, "options": {"temperature": 0}, "messages": msgs})
            r.raise_for_status()
            return r.json()["message"]["content"].strip()
        if BACKEND == "openai":
            if not OPENAI_API_KEY:
                raise RuntimeError("OPENAI_API_KEY is not set")
            url, headers = f"{OPENAI_BASE_URL}/chat/completions", {"Authorization": f"Bearer {OPENAI_API_KEY}"}
            payload = {"model": OPENAI_MODEL, "temperature": 0, "messages": msgs}
            reasoning = "gpt-oss" in OPENAI_MODEL
            if reasoning:  # reasoning models can spend the whole budget thinking and return nothing
                payload.update({"reasoning_effort": "low", "max_completion_tokens": 3000})
            r = requests.post(url, headers=headers, json=payload, timeout=120)
            if r.status_code == 400 and reasoning:  # provider rejected the extra settings: retry plainly
                payload.pop("reasoning_effort"); payload.pop("max_completion_tokens")
                r = requests.post(url, headers=headers, json=payload, timeout=120)
            r.raise_for_status()
            choice = r.json()["choices"][0]
            text = (choice["message"].get("content") or "").strip()
            if not text:
                raise RuntimeError(f"The model returned an empty reply (finish_reason={choice.get('finish_reason')}, "
                                   f"model={OPENAI_MODEL}). Try again, or set OPENAI_MODEL to a different model.")
            return text
    except requests.RequestException as e:
        hint = ""
        if getattr(e, "response", None) is not None and e.response.status_code == 404 and BACKEND == "openai":
            hint = (f" A 404 from an OpenAI-compatible API usually means the model name '{OPENAI_MODEL}' is not "
                    f"available (providers retire models). Check the provider's model list and set OPENAI_MODEL.")
        raise RuntimeError(f"The language model call failed ({BACKEND}, {model_name()}): {e}.{hint}")
    raise RuntimeError(f"Unknown LLM_BACKEND '{BACKEND}'")


MAX_CORRECTIONS = 2


def _problems(check: dict) -> list:
    out = [f"The number {n} does not appear in the findings or data; remove it." for n in check["unverified"]]
    out += [f"In the sentence \"{m['sentence']}\", {m['number']} is given to {', '.join(m['said_about'])}, but in the "
            f"findings it belongs to {', '.join(m['belongs_to'])}. Attach it to the right subject or remove it."
            for m in check.get("misattributed", [])]
    out += [f"Remove the claim about {w}: the findings do not mention it." for w in check.get("unsupported_terms", [])]
    out += [f"Remove the word '{w}': state the numbers instead of judging the size of the change."
            for w in check.get("size_words", [])]
    out += [f"Remove '{w}': write only about the match, never about the findings, the data or the instructions."
            for w in check.get("meta_talk", [])]
    return out


def write(result: dict) -> dict:
    """Write the summary, check it, and if the check fails, show the model exactly what failed and ask for a
    corrected version (at most MAX_CORRECTIONS times). Every attempt and its check are kept."""
    prompt, found = build_prompt(result)
    if BACKEND in ("none", "stub"):
        return {"prompt": prompt, "text": "", "check": None, "findings": found, "attempts": []}
    attempts, request = [], prompt
    for _ in range(MAX_CORRECTIONS + 1):
        text = _call(request)
        if not text.strip():
            raise RuntimeError(f"The model ({model_name()}) returned an empty reply.")
        check = validate(text, result, found)
        attempts.append({"text": text, "check": check})
        if check["passed"]:
            break
        fixes = "\n".join(f"- {p}" for p in _problems(check))
        request = (f"{prompt}\n\nYour previous version:\n{text}\n\nAn automatic check found these problems:\n{fixes}\n\n"
                   "Rewrite the summary fixing only these problems. Keep everything else the same.")
    return {"prompt": prompt, "text": text, "check": check, "findings": found, "attempts": attempts}
