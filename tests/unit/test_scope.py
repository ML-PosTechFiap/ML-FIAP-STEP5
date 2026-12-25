"""Product-scope guardrail: questions about another brand or device are refused, router-world questions are not."""

import pytest

from src.guardrails.models import Reason
from src.guardrails.scope import (
    DEVICE_SETTINGS_MESSAGE,
    OUT_OF_PRODUCT_MESSAGE,
    check_product_scope,
    find_foreign_product,
    manual_vocabulary,
    other_product,
)
from src.rag.evaluation import (
    DEVICE_QUESTIONS,
    EVAL_QUESTIONS,
    NEAR_DOMAIN_QUESTIONS,
    NON_TECHNICAL_QUESTIONS,
    OTHER_PRODUCT_QUESTIONS,
    SHORT_QUESTIONS,
)
from src.rag.ingestion.loader import load_manuals

# A small vocabulary is enough for the unit cases; the lists of questions use the real manual's words.
VOCABULARY = manual_vocabulary(["Press the RESET button on the router. Wi-Fi LED amber. Support: Monday to Friday."])


@pytest.fixture(scope="module")
def manual_words(manual_dir):
    return manual_vocabulary(page.page_content for page in load_manuals(manual_dir))


@pytest.mark.parametrize(
    ("question", "found"),
    [
        ("my Netgear Orbi LED is amber", "netgear"),
        ("warranty for my Samsung fridge", "fridge"),
        ("My Linksys router keeps rebooting", "linksys"),
        ("My ASUS RT-AX88U has a red light", "rt-ax88u"),
        ("Can I use my Huawei router as a mesh node?", "huawei router"),
        ("Why is the light on my Xfinity gateway blinking?", "Xfinity"),
        ("How do I change the Wi-Fi name on my Huawei HG8245?", "HG8245"),
        ("What is the warranty on my iPhone?", "iPhone"),
    ],
)
def test_other_brands_and_devices_are_other_products(question, found):
    assert other_product(question, VOCABULARY) == found
    result = check_product_scope(question, VOCABULARY)
    assert result.blocked and result.reason == Reason.OUT_OF_SCOPE and result.message == OUT_OF_PRODUCT_MESSAGE


@pytest.mark.parametrize(
    "question",
    [
        "My phone cannot see the Wi-Fi network",
        "My laptop does not get an IP address from the router",
        "My modem has no link light, what should I check?",
        "How do I connect my smart TV to the Wi-Fi?",
        "My Samsung phone cannot connect to the 5 GHz network",
        "How do I reset my router? Reset the router with the RESET button.",
        "HOW DO I RESET MY ROUTER",
        "Can I connect my printer to the USB port?",
    ],
)
def test_router_world_questions_are_not_other_products(question):
    assert other_product(question, VOCABULARY) is None
    assert not check_product_scope(question, VOCABULARY).blocked


def test_naming_the_product_keeps_the_question_in_scope():
    assert other_product("Can I use my Netgear extender with the Orbitlink AX3000?", VOCABULARY) is None
    assert other_product("My Samsung fridge is next to the AX3000", VOCABULARY) is None


def test_the_first_word_of_a_sentence_is_not_a_name():
    assert other_product("Factory reset. Hold the button.", VOCABULARY) is None
    assert other_product("My router is amber. How do I fix it?", VOCABULARY) is None
    assert other_product("The light is amber. Samsung says wait", VOCABULARY) is None  # first word of a sentence
    assert other_product("The light is amber. Then Samsung says wait", VOCABULARY) == "Samsung"


def test_names_and_model_codes_are_not_judged_without_a_vocabulary():
    # A vendor list still applies; the rules that need the manual's words do not.
    assert other_product("Why is my Xfinity gateway blinking?") is None
    assert other_product("My HG8245 is red") is None
    assert other_product("My Netgear is red") == "netgear"


@pytest.mark.parametrize("code", ["WPA3", "AX3000", "E102", "2.4 GHz", "5GHz"])
def test_standards_and_manual_codes_are_not_model_codes(code):
    assert other_product(f"Does it support {code}? Check the router", VOCABULARY) is None
    assert other_product(f"How do I enable {code} on it", VOCABULARY) is None


def test_the_manual_questions_are_never_refused_by_scope(manual_words):
    questions = [question for question, _ in EVAL_QUESTIONS] + [question for question, _ in SHORT_QUESTIONS]
    questions += NON_TECHNICAL_QUESTIONS
    assert [q for q in questions if other_product(q, manual_words)] == []


def test_near_domain_questions_the_lexical_rule_catches(manual_words):
    """Wi-Fi 7, IPv6 and the price are refused by the scope guardrail; the others (VPN, OpenWrt, port forwarding,
    Bluetooth, the best provider) still depend on the relevance guardrail and the prompt's "not found" answer."""
    refused = {q for q in NEAR_DOMAIN_QUESTIONS if other_product(q, manual_words)}
    assert refused == {
        "Does the router support Wi-Fi 7?",
        "Does the Orbitlink AX3000 support IPv6?",
        "What is the price of the Orbitlink AX3000?",
    }


def test_the_other_product_lists_are_refused(manual_words):
    # Batches A, B and D were used to write the rules; C was written afterwards and never used to change them.
    for batch in ("A", "B", "D"):
        missed = [q for q in OTHER_PRODUCT_QUESTIONS[batch] if not other_product(q, manual_words)]
        assert len(missed) <= 1, missed  # B: "How do I reset my PS5?" has no capital letters pattern
    missed = [q for q in OTHER_PRODUCT_QUESTIONS["C"] if not other_product(q, manual_words)]
    assert len(missed) <= 2, missed


def test_legitimate_device_questions_are_kept(manual_words):
    flagged = [q for batch in DEVICE_QUESTIONS.values() for q in batch if other_product(q, manual_words)]
    assert flagged == ["My PlayStation cannot get an IP address"]


@pytest.mark.parametrize(
    "question",
    [
        "reset network settings on my smart TV",
        "my smart TV's network settings are greyed out",
        "my smart TV can't see the 5 GHz network, how do I reset the TV's network settings?",
        "How do I reset the network settings on my iPhone?",
        "Where are the Wi-Fi settings on my Samsung phone?",
    ],
)
def test_the_network_settings_of_a_client_device_are_that_devices_problem(question):
    finding = find_foreign_product(question, VOCABULARY)
    assert finding is not None and finding.kind == "device_settings"
    result = check_product_scope(question, VOCABULARY)
    assert result.blocked and result.message == DEVICE_SETTINGS_MESSAGE and result.reason == Reason.OUT_OF_SCOPE


@pytest.mark.parametrize(
    "question",
    [
        "my phone can't see the network",
        "my laptop disconnects every hour",
        "How do I connect my modem?",
        "my game console can't connect to the 5 GHz network",
        "My smart TV can't see the 5 GHz network, how do I change the channel on the router?",
        "How do I change the Wi-Fi settings on the router?",
        "Where do I find the network settings of the router?",
        "Reset network settings on my phone so it can join the router again",
    ],
)
def test_client_devices_that_cannot_see_the_network_are_not_refused(question):
    assert find_foreign_product(question, VOCABULARY) is None


@pytest.mark.parametrize(
    ("question", "found"),
    [
        ("my Google Nest Wifi drops clients, how do I enable guest Wi-Fi on it?", "google nest"),
        ("My Xfinity gateway drops clients, how do I enable guest Wi-Fi?", "Xfinity"),
        ("My Vodafone Station drops clients when I enable guest Wi-Fi", "Vodafone"),
        ("My Starlink mesh nodes keep dropping", "Starlink"),
        ("my printer driver will not install", "printer driver"),
        ("How do I install the driver for my HP printer?", "install the driver"),
    ],
)
def test_a_product_name_before_a_network_noun_owns_the_problem_whatever_the_wifi_words(question, found):
    assert other_product(question, VOCABULARY) == found


def test_a_name_before_a_client_device_is_not_a_network_product():
    # the same Wi-Fi words, but the name belongs to a client: "Samsung phone", "Roku", "Windows laptop"
    for question in (
        "My Samsung phone drops the Wi-Fi when I walk away",
        "my Roku is slow on the Wi-Fi",
        "My Windows laptop shows the router but cannot join",
    ):
        assert other_product(question, VOCABULARY) is None


@pytest.mark.parametrize(
    "question",
    [
        "Does the router support Wi-Fi 7?",
        "and does it support Wi-Fi 6E?",
        "Does the Orbitlink AX3000 support IPv6?",
        "Is 802.11be supported?",
        "What is the price of the Orbitlink AX3000?",
    ],
)
def test_near_domain_features_are_refused_even_naming_the_product(question):
    finding = find_foreign_product(question, VOCABULARY)
    assert finding is not None and finding.kind == "unsupported"
    assert check_product_scope(question, VOCABULARY).blocked


@pytest.mark.parametrize(
    "question",
    [
        "Is the Wi-Fi 6 (802.11ax) standard supported?",
        "How fast is the 5 GHz band?",
        "Does it support WPA3 and MU-MIMO?",
    ],
)
def test_the_documented_standard_is_not_unsupported(question):
    assert find_foreign_product(question, VOCABULARY) is None


@pytest.mark.parametrize(
    "question",
    ["How fast is the Wi-Fi 2.4 GHz band?", "What channel width does the Wi-Fi 5 GHz band use?"],
)
def test_wifi_band_questions_are_not_a_generation(question, manual_words):
    assert not other_product(question, manual_words)


@pytest.mark.parametrize("question", ["Does it support 802.11ac?", "Does the router work with 802.11n?"])
def test_other_wifi_amendments_are_unsupported(question, manual_words):
    finding = find_foreign_product(question, manual_words)
    assert finding is not None and finding.kind == "unsupported"


@pytest.mark.parametrize(
    "question",
    ["What does the router cost?", "What does it cost?", "How much does it cost?", "How much is the router?"],
)
def test_cost_questions_are_unsupported(question, manual_words):
    assert other_product(question, manual_words)


@pytest.mark.parametrize(
    "question",
    [
        "Does enabling WPA3 have a performance cost on the router?",
        "What is the speed cost of guest Wi-Fi?",
    ],
)
def test_non_price_cost_phrases_are_not_refused(question, manual_words):
    assert other_product(question, manual_words) is None
