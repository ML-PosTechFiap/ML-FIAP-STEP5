import pytest

from src.ml.prediction.predictor import Prediction
from src.rag.routing import (
    INTENT_MAX_EVIDENCE,
    MANUAL_MATCH_THRESHOLD,
    TOP2_MIN_PROBABILITY,
    decide_route,
    ticket_intent,
)
from src.rag.service import SupportChatService
from tests.fakes import RecordingChatModel, StubPredictor

TECHNICAL = frozenset({"Technical Support", "IT Support", "Product Support", "Service Outages and Maintenance"})


def route(category, alternatives=(), score=0.2):
    return decide_route(Prediction(category, 0.5, list(alternatives)), score, TECHNICAL, 0.20, 0.55)


def test_defaults_are_the_calibrated_values():
    assert TOP2_MIN_PROBABILITY == 0.25 and MANUAL_MATCH_THRESHOLD == 0.55


def test_technical_prediction_goes_to_rag_by_classifier():
    decision = route("IT Support", [("Customer Service", 0.3)], score=0.1)
    assert decision.to_rag and decision.reason == "classifier"


@pytest.mark.parametrize(
    ("second", "probability", "to_rag"),
    [
        ("Technical Support", 0.24, True),
        ("Technical Support", 0.20, True),
        ("Technical Support", 0.19, False),
        ("Human Resources", 0.40, False),
    ],
)
def test_technical_second_choice_needs_minimum_probability(second, probability, to_rag):
    decision = route("Customer Service", [(second, probability)], score=0.1)
    assert decision.to_rag is to_rag
    assert decision.reason == ("classifier_top2" if to_rag else "not_technical")


def test_only_the_second_choice_counts_for_top2():
    decision = route("Customer Service", [("Billing and Payments", 0.3), ("Technical Support", 0.25)], score=0.1)
    assert not decision.to_rag


@pytest.mark.parametrize(
    ("score", "reason"),
    [(0.66, "manual_match"), (0.55, "manual_match"), (0.50, "not_technical"), (None, "not_technical")],
)
def test_strong_manual_match_goes_to_rag(score, reason):
    decision = route("Returns and Exchanges", [("IT Support", 0.14)], score=score)
    assert decision.reason == reason and decision.to_rag is (reason == "manual_match")
    assert decision.best_score == score


@pytest.mark.parametrize(
    ("text", "queue"),
    [
        ("I was charged twice on my last invoice", "Billing and Payments"),
        ("My card was declined when I renewed my subscription", "Billing and Payments"),
        ("I need a quote for 40 units for my office", "Sales and Pre-Sales"),
        ("Do you offer discounts for bulk purchases?", "Sales and Pre-Sales"),
        ("How many vacation days do I have left?", "Human Resources"),
        ("I changed banks, how do I update my payroll account?", "Human Resources"),
        ("What is the status of my delivery?", "Customer Service"),
        ("My package with the router never arrived", "Customer Service"),
        ("How do I request a return label for the router?", "Returns and Exchanges"),
        # two intents: the queue with more matches wins, a tie goes to the earlier one in the list
        ("Refund my invoice and my payment", "Billing and Payments"),
        ("I want to return the router, it arrived damaged", "Returns and Exchanges"),
    ],
)
def test_ticket_intent_names_the_team_whose_words_the_text_uses(text, queue):
    assert ticket_intent(text) == queue


def test_technical_questions_have_no_ticket_intent():
    from src.rag.evaluation import DEVICE_QUESTIONS, EVAL_QUESTIONS, SHORT_QUESTIONS

    questions = [q for q, _ in EVAL_QUESTIONS] + [q for q, _ in SHORT_QUESTIONS]
    questions += [q for batch in DEVICE_QUESTIONS.values() for q in batch]
    assert [q for q in questions if ticket_intent(q)] == []


def intent_route(category, intent, relevance, alternatives=(), score=0.2):
    return decide_route(
        Prediction(category, 0.5, list(alternatives)), score, TECHNICAL, 0.20, 0.55, intent, relevance, 0.70
    )


@pytest.mark.parametrize(
    ("category", "alternatives", "weak"),
    [("IT Support", [], "classifier"), ("Customer Service", [("Technical Support", 0.3)], "classifier_top2")],
)
def test_an_intent_signal_sends_a_weak_rag_route_to_the_team(category, alternatives, weak):
    overridden = intent_route(category, "Billing and Payments", 0.50, alternatives)
    assert (
        not overridden.to_rag and overridden.reason == "not_technical" and overridden.intent == "Billing and Payments"
    )
    # a strong sentence match of the manual keeps the question in the RAG, as does having no intent signal
    assert intent_route(category, "Billing and Payments", 0.70, alternatives).reason == weak
    assert intent_route(category, None, 0.10, alternatives).reason == weak
    assert intent_route(category, "Billing and Payments", None, alternatives).reason == weak


def test_an_intent_signal_never_adds_a_question_to_the_rag():
    decision = intent_route("Billing and Payments", "Billing and Payments", 0.10)
    assert not decision.to_rag and decision.reason == "not_technical"
    assert intent_route("Billing and Payments", "Billing and Payments", 0.9, score=0.60).reason == "manual_match"
    assert INTENT_MAX_EVIDENCE == 0.70


def chat_service(index, llm, manual_match=0.55):
    return SupportChatService(
        index, llm, TECHNICAL, top_k=4, relevance_threshold=0.2, manual_match_threshold=manual_match
    )


def test_demo_question_classified_as_customer_service_reaches_rag(manual_index):
    # Shape of the demo question: a non-technical queue first, a technical one second above the calibrated threshold
    # (0.25). With the TF-IDF model it was Customer Service 0.32 and Technical Support 0.24 (threshold was 0.20).
    llm = RecordingChatModel(answers=["Hold the RESET button for 10 seconds [page 10]."])
    predictor = StubPredictor("Customer Service", 0.32, [("Technical Support", 0.30)])
    outcome = chat_service(manual_index, llm).answer("How do I perform a factory reset on the router?", predictor)
    assert outcome.status == "answered" and outcome.category == "Customer Service"
    assert outcome.routing.reason == "classifier_top2" and len(llm.prompts) == 1


def test_manual_match_path_in_the_service(manual_index):
    llm = RecordingChatModel(answers=["Hold the RESET button for 10 seconds [page 10]."])
    predictor = StubPredictor("Returns and Exchanges", 0.5, [("Billing and Payments", 0.2)])
    outcome = chat_service(manual_index, llm, manual_match=0.1).answer("factory reset RESET button", predictor)
    assert outcome.status == "answered" and outcome.routing.reason == "manual_match"


def test_non_technical_ticket_is_still_routed_without_llm(manual_index):
    llm = RecordingChatModel(answers=["unused"])
    predictor = StubPredictor("Billing and Payments", 0.84, [("IT Support", 0.06)])
    outcome = chat_service(manual_index, llm).answer("I was charged twice on my last invoice", predictor)
    assert outcome.status == "routed" and outcome.routing.reason == "not_technical"
    assert outcome.routing.best_score is not None and outcome.sources == [] and llm.prompts == []


def test_intent_signal_in_the_service_routes_to_the_team_and_keeps_the_predicted_category(manual_index):
    llm = RecordingChatModel(answers=["must not be called"])
    predictor = StubPredictor("Technical Support")  # the weak classifier says technical
    outcome = chat_service(manual_index, llm).answer("I was charged twice, please refund my invoice", predictor)
    assert outcome.status == "routed" and outcome.routing.reason == "not_technical"
    assert outcome.category == "Technical Support"  # the classifier's prediction is kept (API contract)
    assert outcome.routing.intent == "Billing and Payments" and "financeira" in outcome.answer
    assert llm.prompts == [] and outcome.sources == []


def test_intent_routing_can_be_turned_off_to_measure_it(manual_index):
    llm = RecordingChatModel(answers=["Hold the RESET button [page 10]."])
    off = SupportChatService(manual_index, llm, TECHNICAL, top_k=4, relevance_threshold=0.0, intent_routing=False)
    outcome = off.answer("I was charged twice, please refund my invoice", StubPredictor("Technical Support"))
    assert outcome.routing.reason == "classifier"
