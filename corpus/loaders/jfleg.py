"""JFLEG (keisks/jfleg): 1,501 sentences written by English learners (from the GUG corpus; dev 754, test 747), each
with four human fluency corrections. Only the original learner sentences ({dev,test}/*.src) are yielded, as human
student writing; the corrections (*.ref0-3) are near-duplicate human rewrites and *.spellchecked.src is the source after
an automatic spellchecker. The release contains single tokenised sentences only (no essays or essay ids), so these docs
are far below any document length threshold. EACL_exp/ holds evaluation annotations of the same sentences.
"""
from ._util import doc, open_text

SOURCE = "jfleg"


def load(path):
    for split in ("dev", "test"):
        with open_text(f"{path}/{split}/{split}.src") as fh:
            for i, line in enumerate(fh):
                text = line.strip()
                if text:
                    yield doc(f"{split}-{i}", text, 0, "human", "student_writing", subset=split, line=i)
