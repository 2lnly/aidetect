"""OUTFOX (Koike et al., AAAI 2024), github.com/ryuryukke/OUTFOX: PERSUADE / Feedback Prize student essays (grades 6-12),
each aligned by list index with essays by ChatGPT (gpt-3.5-turbo-0613), text-davinci-003 and FLAN-T5-XXL written for an
essay problem statement; train/valid/test = 14,400/500/500. Test also holds DIPPER paraphrases of each model's essays
and OUTFOX-attacker essays (ChatGPT prompted with detector-labelled examples to write essays that pass as human).

The data files are pickles, but only of flat lists of str. They are NOT unpickled: `_str_list` walks the opcode
stream with pickletools.genops (a parser that never resolves globals or calls anything) and accepts only the opcodes
of a list-of-str pickle, raising on anything else. Skipped: *_problem_statements.pkl and *_contexts.pkl (prompts),
chatgpt/util/*.pkl (retrieval pairs that repeat train texts), config/ (detector thresholds).

group: the essay index shared by the human essay and its AI counterparts (meta["essay_id"] = "<split>-<index>");
an essay whose human text repeats an earlier one (85 repeats) takes the group of the first occurrence.
"""
import os
import pickletools

from ._util import doc

SOURCE = "OUTFOX"

SPLITS = ("train", "valid", "test")
MODELS = {"chatgpt": "gpt-3.5-turbo-0613", "text_davinci_003": "text-davinci-003", "flan_t5_xxl": "flan-t5-xxl"}
_STR = {"BINUNICODE", "SHORT_BINUNICODE", "BINUNICODE8", "UNICODE"}


def _str_list(path):
    """The list of str stored in a pickle file, decoded without unpickling (only list-of-str opcodes are allowed)."""
    with open(path, "rb") as fh:
        data = fh.read()
    stack, memo, marks = [], {}, []
    for op, arg, _pos in pickletools.genops(data):
        n = op.name
        if n in ("PROTO", "FRAME"):
            continue
        if n == "EMPTY_LIST":
            stack.append([])
        elif n == "MARK":
            marks.append(len(stack))
        elif n in _STR:
            stack.append(arg)
        elif n == "MEMOIZE":
            memo[len(memo)] = stack[-1]
        elif n in ("BINPUT", "LONG_BINPUT", "PUT"):
            memo[arg] = stack[-1]
        elif n in ("BINGET", "LONG_BINGET", "GET"):
            stack.append(memo[arg])
        elif n == "APPENDS":
            k = marks.pop()
            items = stack[k:]
            del stack[k:]
            stack[-1].extend(items)
        elif n == "APPEND":
            v = stack.pop()
            stack[-1].append(v)
        elif n == "STOP":
            break
        else:
            raise ValueError(f"{path}: pickle opcode {n} is not part of a list of str; refusing to read it")
    if len(stack) != 1 or not isinstance(stack[0], list) or not all(isinstance(s, str) for s in stack[0]):
        raise ValueError(f"{path}: not a flat list of str")
    return stack[0]


def load(path):
    d = os.path.join(path, "data")
    humans = {s: _str_list(os.path.join(d, "common", s, f"{s}_humans.pkl")) for s in SPLITS}
    first = {}  # human text -> essay id of its first occurrence
    for s in SPLITS:
        for i, t in enumerate(humans[s]):
            first.setdefault(t, f"{s}-{i}")

    def n_check(s, xs, what):
        if len(xs) != len(humans[s]):
            raise ValueError(f"OUTFOX {what}: {len(xs)} texts vs {len(humans[s])} human essays")

    for s in SPLITS:
        for i, t in enumerate(humans[s]):
            eid = f"{s}-{i}"
            yield doc(f"{eid}:human", t, 0, "human", "essay", subset=s, group=first[t], essay_id=eid)
        for m, gen in MODELS.items():
            lms = _str_list(os.path.join(d, m, s, f"{s}_lms.pkl"))
            n_check(s, lms, f"{m}/{s}")
            for i, t in enumerate(lms):
                eid = f"{s}-{i}"
                yield doc(f"{eid}:{m}", t, 1, gen, "essay", subset=s, group=first[humans[s][i]], essay_id=eid)
    # test-set attacks
    for m, gen in MODELS.items():
        xs = _str_list(os.path.join(d, "dipper", m, "test_attacks.pkl"))
        n_check("test", xs, f"dipper/{m}")
        for i, t in enumerate(xs):
            eid = f"test-{i}"
            yield doc(f"{eid}:dipper_{m}", t, 1, gen, "essay", subset="test", group=first[humans["test"][i]],
                      variant="paraphrased", essay_id=eid, attack="dipper",
                      paraphraser="dipper-paraphraser-xxl (lex 60, order 60)")
    xs = _str_list(os.path.join(d, "chatgpt", "test", "test_outfox_attacks.pkl"))
    n_check("test", xs, "outfox attacks")
    for i, t in enumerate(xs):
        eid = f"test-{i}"
        yield doc(f"{eid}:outfox_chatgpt", t, 1, MODELS["chatgpt"], "essay", subset="test",
                  group=first[humans["test"][i]], variant="attack", essay_id=eid, attack="outfox")
