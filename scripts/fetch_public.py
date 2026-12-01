"""Clone every public GitHub source (archive/docs/DATA_SOURCES.md §1-4) into its own new directory under data/raw/
and record it in data/raw/_provenance.tsv. Nothing from the clones is ever executed (no hooks are installed by a
clone; Git LFS smudging is off). Pinned commits (DATA_SOURCES §1) are checked out where recorded, otherwise today's
HEAD; the commit actually checked out is recorded.

  .venv/bin/python -I scripts/fetch_public.py [--only NAME,...] [--jobs 8]
"""
import argparse
import datetime
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
PROV = os.path.join(RAW, "_provenance.tsv")
GH = "https://github.com/"

# (directory under data/raw, repository, pinned commit or None, licence as stated by the source, role/notes)
SOURCES = [
    # §2 the 36 public datasets
    ("LLM-AI-Generated-Text-Detection", "toshan07/LLM-AI-Generated-Text-Detection", None, "none in repo; DAIGT v2 Kaggle terms UNVERIFIED", "DAIGT v2 copy; essays"),
    ("OUTFOX", "ryuryukke/OUTFOX", None, "Apache-2.0 (repo LICENSE)", "essays"),
    ("ELLIPSE-Corpus", "scrosseye/ELLIPSE-Corpus", None, "CC BY 4.0 (README)", "essays; test zip password in README"),
    ("Assessing-LLM-Text-Detection-in-Educational-Contexts", "lukasgehring/Assessing-LLM-Text-Detection-in-Educational-Contexts", None, "CC BY-NC-SA 4.0 (README)", "GEDE; essays"),
    ("truth-mirror", "baoguangsheng/truth-mirror", None, "MIT (repo LICENSE)", "HART"),
    ("ghostbuster-data", "vivek3141/ghostbuster-data", None, "CC BY 3.0 (repo LICENSE)", ""),
    ("ArguGPT", "huhailinguist/ArguGPT", None, "none in repo; HF mirror card says 'cc'", ""),
    ("ChatGPT-Detector-Bias", "weixin-liang/ChatGPT-Detector-Bias", None, "MIT (README badge)", "held-out; set bias"),
    ("human_detectors", "jenna-russell/human_detectors", None, "MIT (repo LICENSE)", "held-out; set humdet"),
    ("2026-AI-DETECTOR-BENCHMARK", "mattc95/2026-AI-DETECTOR-BENCHMARK", "f802ae0", "MIT (repo LICENSE)", "held-out; set bench2026"),
    ("ai-polished-text", "ShoumikSaha/ai-polished-text", None, "none found", "held-out"),
    ("chatgpt-student-essay-study", "sherbold/chatgpt-student-essay-study", None, "Apache-2.0 (repo LICENSE)", "held-out"),
    ("stylometric-ai-detection", "rongzhichen/stylometric-ai-detection", None, "code MIT; generated essays research use (README)", ""),
    ("ArGPT", "C4AI/ArGPT", None, "no licence; README asks for citation", ""),
    ("BiScope", "MarkGHX/BiScope", None, "CC BY-SA 4.0 (repo LICENSE)", ""),
    ("AdaDetectGPT", "Mamba413/AdaDetectGPT", None, "none found", ""),
    ("Binoculars", "ahans30/Binoculars", None, "BSD-3-Clause (repo LICENSE)", ""),
    ("CHEAT", "botianzhe/CHEAT", None, "MIT (repo LICENSE)", ""),
    ("CheckGPT", "liuzey/CheckGPT", None, "none found", ""),
    ("DALD", "cong-zeng/DALD", None, "none found", ""),
    ("DNA-GPT", "Xianjun-Yang/DNA-GPT", None, "MIT (repo LICENSE)", ""),
    ("DetectRL", "NLP2CT/DetectRL", None, "none found", ""),
    ("ImBD", "Jiaqi-Chen-00/ImBD", None, "Apache-2.0 (repo LICENSE)", ""),
    ("LLM-DetectAIve", "mbzuai-nlp/LLM-DetectAIve", None, "none found", ""),
    ("Lastde_Detector", "TrustMedia-zju/Lastde_Detector", None, "none found", ""),
    ("M4", "mbzuai-nlp/M4", None, "none found", ""),
    ("MixSet", "Dongping-Chen/MixSet", None, "none found", ""),
    ("RaidarLLMDetect", "cvlab-columbia/RaidarLLMDetect", None, "none found", ""),
    ("ReMoDetect", "hyunseoklee-ai/ReMoDetect", None, "none found", ""),
    ("SeqXGPT", "Jihuai-wpy/SeqXGPT", None, "Apache-2.0 (repo LICENSE)", ""),
    ("TOCSIN", "Shixuan-Ma/TOCSIN", None, "MIT (repo LICENSE)", ""),
    ("Text-Fluoroscopy", "Fish-and-Sheep/Text-Fluoroscopy", None, "none found", ""),
    ("chatgpt-comparison-detection-HC3-Plus", "suu990901/chatgpt-comparison-detection-HC3-Plus", None, "none found", ""),
    ("fast-detect-gpt", "baoguangsheng/fast-detect-gpt", None, "MIT (repo LICENSE)", ""),
    ("glimpse", "baoguangsheng/glimpse", None, "MIT (repo LICENSE)", ""),
    ("jfleg", "keisks/jfleg", None, "CC BY-NC-SA 4.0 (README)", ""),
    # §3 the 2025-26 frontier collection
    ("frontier/pablocaeg_sloptotal", "pablocaeg/sloptotal", "8b9f657", "MIT (repo LICENSE)", "SlopBench; held-out; set slop"),
    ("frontier/pangramlabs_EditLens", "pangramlabs/EditLens", "05a588f", "CC BY-NC-SA 4.0 (README)", "EditLens; held-out; also the Pangram TOEFL CSV"),
    ("frontier/fjc2005_detectanyllm", "fjc2005/detectanyllm", None, "Pi-Lab License 1.0 (non-commercial)", "MIRAGE; held-out"),
    ("frontier/hsnmzhrr_ai-detector-benchmark", "hsnmzhrr/ai-detector-benchmark", None, "none found", "yt-script-benchmark; held-out"),
    ("frontier/HumanizerBench_humanizerbench", "HumanizerBench/humanizerbench", None, "code MIT; data CC BY 4.0", "split by humanizer tool"),
    ("frontier/Xiaoweizhu57_DNA-DetectLLM", "Xiaoweizhu57/DNA-DetectLLM", None, "academic research purposes only (README)", "training"),
    ("frontier/EQ-bench_creative-writing-bench", "EQ-bench/creative-writing-bench", None, "none found", "training (folder UNVERIFIED)"),
    ("frontier/lechmazur_writing", "lechmazur/writing", None, "none found", "training"),
    ("frontier/sam-paech_slop-forensics", "sam-paech/slop-forensics", None, "MIT (repo LICENSE)", "training (folder UNVERIFIED)"),
    # §4 evaluation-only and comparison inputs
    ("AI-Detection-Student-Writing", "scrosseye/AI-Detection-Student-Writing", "c56894d", "CC BY-NC-SA 4.0 (README)", "set kaggle"),
    ("ASAP", "alex-karev/ASAP", None, "Kaggle competition terms (UNVERIFIED)", "set asap (GitHub copy; first build's copy unknown)"),
    ("flagged", "Dek0rta/flagged", "be26fd3", "code MIT; essays keep upstream licences", "comparison on ELLIPSE"),
    ("persuade_corpus_2.0", "scrosseye/persuade_corpus_2.0", None, "CC BY 4.0 (README)", "README only (CSVs on Google Drive)"),
]


def run(cmd, cwd=None):
    env = {**os.environ, "GIT_LFS_SKIP_SMUDGE": "1", "GIT_TERMINAL_PROMPT": "0"}
    return subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)


def fetch(src):
    d, repo, pin, lic, note = src
    dest = os.path.join(RAW, d)
    url = GH + repo
    if os.path.exists(os.path.join(dest, ".git")):
        head = run(["git", "rev-parse", "HEAD"], cwd=dest).stdout.strip()
        return d, url, head, lic, note, "exists"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if pin:
        r = run(["git", "clone", "--filter=blob:none", "--no-checkout", url, dest])
        if r.returncode == 0:
            r = run(["git", "checkout", "-q", pin], cwd=dest)
    else:
        r = run(["git", "clone", "--depth", "1", url, dest])
    if r.returncode != 0:
        return d, url, "", lic, note, "FAILED: " + r.stderr.strip()[-300:]
    head = run(["git", "rev-parse", "HEAD"], cwd=dest).stdout.strip()
    return d, url, head, lic, note, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    only = set(filter(None, args.only.split(",")))
    todo = [s for s in SOURCES if not only or s[0] in only]
    with ThreadPoolExecutor(args.jobs) as ex:
        res = list(ex.map(fetch, todo))
    have = set()
    if os.path.exists(PROV):
        have = {l.split("\t")[0] for l in open(PROV, encoding="utf-8")}
    today = datetime.date.today().isoformat()
    with open(PROV, "a", encoding="utf-8") as fh:
        for d, url, head, lic, note, status in res:
            print(f"{status:8s} {d} {head[:12]}")
            if status in ("ok", "exists") and f"data/raw/{d}" not in have:
                pinned = next(s[2] for s in SOURCES if s[0] == d)
                n = note + (f"; pinned {pinned} (DATA_SOURCES §1)" if pinned else "; today's HEAD")
                fh.write(f"data/raw/{d}\t{url}\t{head}\t{lic}\t{today}\t{n.strip('; ')}\n")


if __name__ == "__main__":
    main()
