"""LLM-DetectAIve (Abassy et al. 2024, fine-grained MGT detection demo; github.com/mbzuai-nlp/LLM-DetectAIve).

The repository only ships the demo's "human detector playground" samples: script/samples.json, a list of 80
[text, class] pairs (20 per class), all student-style essays (PERSUADE-type prompts: driverless cars, face on Mars,
Electoral College...). The full training data (M4GT-based, ~300k texts) is not in the repository (Hugging Face only).

Classes: "human" -> 0; "llm" -> 1 plain; "machine-humanized" (machine-written, then humanized by an LLM) -> 1
variant "humanized"; "machine-polished" (human-written, polished by an LLM) -> -1 variant "polished".
Generators are not given ("unknown"). No pairing information, so group is None.
"""
import os

from ._util import doc, read_json

SOURCE = "LLM-DetectAIve"

CLASSES = {"human": (0, "plain"), "llm": (1, "plain"), "machine-humanized": (1, "humanized"),
           "machine-polished": (-1, "polished")}


def load(path):
    rel = "script/samples.json"
    for i, (text, cls) in enumerate(read_json(os.path.join(path, rel))):
        label, variant = CLASSES[cls]
        yield doc(f"{rel}:{i}", text, label, "human" if label == 0 else "unknown", "essay", subset="samples",
                  variant=variant, cls=cls)
