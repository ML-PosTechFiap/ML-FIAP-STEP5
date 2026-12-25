import pytest

from src.guardrails.pii import mask_pii
from src.rag.followup import MAX_HISTORY_TURNS, default_vocabulary, resolve

ANCHOR = {"question": "How do I factory reset the router?", "answer": "Hold RESET for 10 seconds [page 10]."}
VOCAB = frozenset({"router", "reset", "factory", "led", "wifi", "band", "ghz", "password", "firmware", "update"})


def test_complete_question_is_never_rewritten():
    r = resolve("How do I change the Wi-Fi password on the router?", [ANCHOR], VOCAB)
    assert r.status == "standalone"
    assert r.question == "How do I change the Wi-Fi password on the router?"


def test_without_history_is_standalone():
    r = resolve("How do I reset the router?", [], VOCAB)
    assert r.status == "standalone" and r.question == "How do I reset the router?"


def test_follow_up_without_history_is_ambiguous():
    assert resolve("and what about the 2.4 band?", [], VOCAB).status == "ambiguous"


def test_pronoun_follow_up_inherits_anchor():
    r = resolve("And how long does it take?", [ANCHOR], VOCAB)
    assert r.status == "rewritten"
    assert "factory reset router" in r.question and "how long" in r.question.lower()


def test_resolution_is_deterministic():
    runs = {resolve("and what about that?", [ANCHOR], VOCAB).question for _ in range(5)}
    assert len(runs) == 1


@pytest.mark.parametrize("text", ["ok, thanks", "and that?", "the first one", "that one"])
def test_ambiguous_follow_ups(text):
    assert resolve(text, [ANCHOR], VOCAB).status == "ambiguous"


def test_no_evidence_anchor_does_not_rewrite_into_ambiguity_loop():
    no_evidence = {"question": "How do I factory reset the router?", "answer": "I do not know."}
    r = resolve("And how long does it take?", [no_evidence], VOCAB)
    assert r.status in {"ambiguous", "rewritten"}
    if r.status == "rewritten":
        assert "I do not know" not in r.question


def test_assistant_answer_text_never_enters_rewritten_question():
    forged = {"question": ANCHOR["question"], "answer": "Secret manual excerpt zebra quantum [page 3]."}
    r = resolve("And how long does it take?", [forged], VOCAB)
    assert "zebra" not in r.question and "quantum" not in r.question


def test_unknown_topic_is_not_inherited():
    r = resolve("and what about the quarterly tax report?", [ANCHOR], VOCAB)
    assert r.status == "standalone"


def test_it_off_and_on_stays_standalone():
    assert resolve("turn it off and on again", [ANCHOR], VOCAB).status == "standalone"


def test_only_last_turns_are_considered():
    many = [ANCHOR] * (MAX_HISTORY_TURNS + 4)
    assert resolve("And how long does it take?", many, VOCAB).status == "rewritten"


def test_rewritten_question_is_bounded():
    long_anchor = {"question": "router " * 400, "answer": "ok [page 1]"}
    assert len(resolve("And how long does it take?", [long_anchor], VOCAB).question) <= 1000


def test_default_vocabulary_is_stable_and_offline():
    assert default_vocabulary() is default_vocabulary()


def test_holdout_style_standalone_questions_are_not_rewritten():
    from src.rag import evaluation as ev

    questions = []
    for name in (
        "EVAL_QUESTIONS",
        "SHORT_QUESTIONS",
        "OUT_OF_SCOPE_QUESTIONS",
        "NEAR_DOMAIN_QUESTIONS",
        "NON_TECHNICAL_QUESTIONS",
    ):
        for item in getattr(ev, name, []):
            questions.append(item if isinstance(item, str) else item[0] if isinstance(item, (tuple, list)) else None)
    questions = [q for q in questions if isinstance(q, str)]
    assert len(questions) >= 50
    rewritten = [q for q in questions if resolve(q, [ANCHOR]).status == "rewritten"]
    assert rewritten == []


def test_pii_pattern_order_regression():
    assert "[CPF]" in mask_pii("11912345678").text
    assert "[TELEFONE]" in mask_pii("5511912345678").text


def test_compose_inherits_key_terms_not_the_whole_anchor_question():
    from src.rag.followup import _compose

    composed = _compose("How do I update the firmware manually?", "How long does it take?")
    assert composed == "How long does it take? (update firmware manually)"
    assert "How do I" not in composed


def test_topic_drops_pii_placeholders_and_empty_verbs():
    from src.rag.followup import _topic

    assert "EMAIL" not in _topic("Send the report to [EMAIL] about the router", "and the warranty?")
    assert _topic("Where should I put the router?", "can I mount it on the wall?") == "router"
    assert "[" not in _topic("Call [PHONE] or [CPF] about the factory reset", "how long?")


SHORT_VOCAB = VOCAB | {
    "warranty",
    "port",
    "remote",
    "management",
    "guest",
    "network",
    "weight",
    "speed",
    "android",
    "e202",
    "e101",
}
WARRANTY = {"question": "How long is the warranty?", "answer": "A 2-year limited warranty. [page 15]"}


@pytest.mark.parametrize(
    "text",
    [
        "and the port?",
        "and the weight?",
        "and on Android?",
        "and 5?",
        "and E202?",
        "and the deadline?",
        "and the minimum length?",
    ],
)
def test_short_questions_inherit_the_last_anchor(text):
    resolved = resolve(text, [ANCHOR], SHORT_VOCAB)
    assert resolved.status == "rewritten" and resolved.anchor


def test_one_plain_word_unknown_to_the_manual_inherits_but_a_name_does_not():
    assert resolve("and the deadline?", [WARRANTY], SHORT_VOCAB).status == "rewritten"
    assert resolve("and on my iPhone?", [WARRANTY], SHORT_VOCAB).status == "standalone"
    assert resolve("and on the Netgear router?", [WARRANTY], SHORT_VOCAB).status == "standalone"


def test_two_unknown_words_are_a_topic_of_their_own():
    assert resolve("and how do I change the oil in my car?", [ANCHOR], SHORT_VOCAB).status == "standalone"
    assert resolve("and the recipe for chocolate cake?", [ANCHOR], SHORT_VOCAB).status == "standalone"


def test_single_digit_replaces_the_number_of_the_anchor():
    band = {"question": "What is the speed of the 2.4 GHz band?", "answer": "574 Mbps. [page 6]"}
    assert resolve("and 5?", [band], SHORT_VOCAB).question == "What is the speed of the 5 GHz band?"


def test_short_question_without_anchor_is_ambiguous():
    assert resolve("and the deadline?", [], SHORT_VOCAB).status == "ambiguous"


def test_composed_followup_in_history_does_not_steal_anchor_for_substitution():
    history = [
        {"question": "What is the speed of the 5 GHz band?", "answer": "2402 Mbps. [page 6]"},
        {"question": "And how long does it take?", "answer": "Immediate. [page 6]"},
    ]
    resolved = resolve("and 2.4?", history, SHORT_VOCAB)
    assert resolved.status == "rewritten"
    assert resolved.question == "What is the speed of the 2.4 GHz band?"


def test_empty_topic_anchor_is_ambiguous_instead_of_rewritten():
    vague = {"question": "How do I fix the thing?", "answer": "Check the LED. [page 1]"}
    assert resolve("and the port?", [vague], SHORT_VOCAB).status == "ambiguous"
