import pytest

from src.ml.prediction.predictor import Prediction
from src.rag.routing import MANUAL_MATCH_THRESHOLD, TOP2_MIN_PROBABILITY, decide_route
from src.rag.service import SupportChatService
from tests.fakes import RecordingChatModel, StubPredictor

TECHNICAL = frozenset({"Technical Support", "IT Support", "Product Support", "Service Outages and Maintenance"})


def route(category, alternatives=(), score=0.2):
    return decide_route(Prediction(category, 0.5, list(alternatives)), score, TECHNICAL, 0.20, 0.55)


def test_defaults_are_the_calibrated_values():
    assert TOP2_MIN_PROBABILITY == 0.20 and MANUAL_MATCH_THRESHOLD == 0.55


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


def chat_service(index, llm, manual_match=0.55):
    return SupportChatService(
        index, llm, TECHNICAL, top_k=4, relevance_threshold=0.2, manual_match_threshold=manual_match
    )


def test_demo_question_classified_as_customer_service_reaches_rag(manual_index):
    # Real numbers of the demo question: Customer Service 0.32, Technical Support second with 0.24.
    llm = RecordingChatModel(answers=["Hold the RESET button for 10 seconds [page 10]."])
    predictor = StubPredictor("Customer Service", 0.32, [("Technical Support", 0.24)])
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
