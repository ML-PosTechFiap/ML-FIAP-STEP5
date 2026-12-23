"""The offline answerer through POST /chat with the real embedding model, on questions that used to get wrong answers.

Runs in a subprocess: the embedding model (torch) and FAISS in the same process as the rest of the suite crash with
a segmentation fault on some machines (duplicate OpenMP runtimes). Skipped when the model is not in the local Hugging
Face cache (CI has no network), so it never downloads anything."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.config import EMBEDDING_MODEL

ROOT = Path(__file__).resolve().parent.parent.parent


def _model_is_cached() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache

        return isinstance(try_to_load_from_cache(EMBEDDING_MODEL, "config.json"), str)
    except Exception:  # noqa: BLE001 - any problem means "not available here"
        return False


pytestmark = pytest.mark.skipif(not _model_is_cached(), reason="embedding model not in the local cache")

QUESTIONS = [
    ("How do I factory reset the router?", ["paper clip", "RESET button"], ["Restart (reboot)"], 10),
    ("How do I change the Wi-Fi password?", ["Settings > Wireless"], ["WPA3-Personal"], 6),
    ("How far should I place the router from walls?", ["elevated"], ["Step 1"], 4),
    ("Can I use the router as a mesh node?", ["Mesh: up to three"], ["Reset and Recovery"], 6),
    ("What does a solid amber Internet LED mean?", ["no internet access"], ["LED State Meaning"], 11),
    ("Can I power it with my old phone charger?", ["different adapter"], ["Não encontrei"], 2),
    ("How do I just reboot the router without losing my settings?", ["Settings are kept"], ["Factory reset"], 10),
    (
        "The power light is blinking amber during the update. Can I unplug it?",
        ["Power LED blinks amber", "about 5 minutes", "Do NOT turn off"],
        [],
        9,
    ),
    ("What does error code E201 mean?", ["Download the .bin file again"], ["E101", "E102"], 13),
]

# Cases found by the independent question sets, as questions of our own: other brands and devices are refused,
# legitimate questions about a phone, laptop or modem and short ones are answered from the right page.
REFUSED = [
    "my Netgear Orbi LED is amber",
    "warranty for my Samsung fridge",
    "reset network settings on my smart TV",
    "my printer driver will not install",
    "my Google Nest Wifi drops clients, how do I enable guest Wi-Fi on it?",
    "my smart TV can't see the 5 GHz network, how do I reset the TV's network settings?",
]
ANSWERED = [
    ("My phone cannot see the Wi-Fi network", 12),
    ("How do I connect my laptop to the guest network?", 8),
    ("Can I connect my printer to the USB port?", 3),
    ("my game console can't connect to the 5 GHz network", 12),
    ("How do I reboot?", 10),
    ("warranty", 15),
    ("Forgot administrator password", 12),
    ("How do I contact support?", 15),
]

SCRIPT = """
import json, sys
from pathlib import Path
from fastapi.testclient import TestClient
from api.main import create_app
from src.config import CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL, EVIDENCE_THRESHOLD, TECHNICAL_QUEUES
from src.rag.generation.llm import llm_from_env
from src.rag.retrieval.vectorstore import ManualIndex, local_embeddings
from src.rag.service import SupportChatService

model_path, manual_dir, questions = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
embeddings = local_embeddings(EMBEDDING_MODEL)
index = ManualIndex.from_folder(Path(manual_dir), embeddings, CHUNK_SIZE, CHUNK_OVERLAP, None, EMBEDDING_MODEL)
llm = llm_from_env("offline", embeddings=embeddings)
service = SupportChatService(index, llm, TECHNICAL_QUEUES, top_k=4, relevance_threshold=EVIDENCE_THRESHOLD,
                             manual_match_threshold=0.0)
bodies = []
with TestClient(create_app(Path(model_path), chat_service_factory=lambda: service)) as client:
    for question in questions:
        bodies.append(client.post("/chat", json={"question": question}).json())
print("BODIES=" + json.dumps(bodies))
"""


@pytest.fixture(scope="module")
def bodies(toy_model_path, manual_dir):
    questions = [question for question, *_ in QUESTIONS] + REFUSED + [question for question, _ in ANSWERED]
    result = subprocess.run(
        [sys.executable, "-c", SCRIPT, str(toy_model_path), str(manual_dir), json.dumps(questions)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONPATH": str(ROOT)},
    )
    assert result.returncode == 0, result.stderr[-2000:]
    line = next(line for line in result.stdout.splitlines() if line.startswith("BODIES="))
    return json.loads(line.removeprefix("BODIES="))


@pytest.mark.parametrize("position", range(len(QUESTIONS)))
def test_problem_questions_get_the_sentence_that_answers_them(bodies, position):
    question, must_contain, must_not_contain, page = QUESTIONS[position]
    body = bodies[position]
    assert body["status"] == "answered", (question, body)
    assert all(text in body["answer"] for text in must_contain), body["answer"]
    assert not any(text in body["answer"] for text in must_not_contain), body["answer"]
    assert f"[page {page}]" in body["answer"] and page in [source["page"] for source in body["sources"]]
    assert set(body) == {"status", "answer", "category", "confidence", "sources", "routing", "guardrails"}


@pytest.mark.parametrize("position", range(len(REFUSED)))
def test_other_brands_and_devices_are_refused_not_answered_from_our_manual(bodies, position):
    body = bodies[len(QUESTIONS) + position]
    assert body["status"] == "out_of_scope", (REFUSED[position], body)
    assert body["sources"] == [] and "Orbitlink AX3000" in body["answer"]
    assert set(body) == {"status", "answer", "category", "confidence", "sources", "routing", "guardrails"}
    assert body["guardrails"]["reason"] == "RETRIEVAL_OUT_OF_SCOPE"


@pytest.mark.parametrize("position", range(len(ANSWERED)))
def test_legitimate_short_and_device_questions_are_answered_from_the_right_page(bodies, position):
    question, page = ANSWERED[position]
    body = bodies[len(QUESTIONS) + len(REFUSED) + position]
    assert body["status"] == "answered", (question, body)
    assert f"[page {page}]" in body["answer"], (question, body["answer"])
