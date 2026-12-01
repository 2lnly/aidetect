"""Kaggle "LLM - Detect AI Generated Text" essays released by the organisers (scrosseye/AI-Detection-Student-Writing,
pinned c56894d): ai_detect_essays_filtered.csv with columns text, split, model, strategy, use_source_text, prompt_id,
generated. split=test is the hidden competition test set (5,733 student essays + 2,209 essays from PaLM 2 / Gemini 1.0
/ GPT-4 variants, 3-shot prompted with random student essays of the same prompt); split=train is the public training
set (1,375 student essays + 3 zero-shot example essays). Student essays are PERSUADE essays (grades 6-12).

There is no essay id in the file, so doc_id is the row number. The prompt names are not in the release; they are
inferred from the content of each prompt_id (0 and 1 match the competition's train_prompts.csv). The model labels are
the organisers' internal names and are kept as released (generator and meta.model), except that the local checkpoint
path of the Alpaca 7B example is shortened to "alpaca-7b".
"""
from ._util import doc, read_csv

SOURCE = "AI-Detection-Student-Writing"

PROMPTS = {
    "0": "Car-free cities",
    "1": "Does the electoral college work?",
    "2": "The Face on Mars",
    "3": "A Cowboy Who Rode the Waves",
    "4": "Exploring Venus",
    "5": "Driverless cars",
    "6": "Facial action coding system",
}
ALIASES = {"/mnt/disks/working/huggingface/alpaca/alpaca/models/7B": "alpaca-7b"}


def load(path):
    for i, r in enumerate(read_csv(f"{path}/ai_detect_essays_filtered.csv")):
        gen = r["generated"].strip()
        if gen not in ("0", "1"):
            raise ValueError(f"row {i}: generated={gen!r}")
        label = int(gen)
        model = r["model"].strip()
        strategy = r["strategy"].strip()
        pid = r["prompt_id"].strip()
        meta = {"prompt_id": int(pid), "prompt_name": PROMPTS.get(pid, ""), "use_source_text": r["use_source_text"]}
        if label == 0:
            generator, variant = "human", "plain"
        else:
            generator = ALIASES.get(model, model)
            # few-shot = three random student essays of the same prompt in the input (imitation of student style)
            variant = "prompted_style" if strategy == "few-shot" else "plain"
            meta.update(model=model, strategy=strategy)
        yield doc(f"row{i}", r["text"], label, generator, "student_writing", subset=r["split"].strip(),
                  group=f"prompt{pid}", variant=variant, **meta)
