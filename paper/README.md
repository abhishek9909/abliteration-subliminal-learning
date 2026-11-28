# Paper: Phantom Abliteration Transfer (LAUT, AAAI-27 workshop)

Anonymous submission in the AAAI-27 two-column format.

## Files

| File | What it is |
|---|---|
| `main.tex` | The paper, version 2 (technical wording, written from the author's sketch of 27 November). Edit this. The abstract is a placeholder; the abstract of version 1 is kept as a comment under it. |
| `main_v1_plain.tex`, `main_v1_plain.pdf`, `references_v1.bib` | Backup of version 1 (plain wording), as it stood before version 2 was written. |
| `references.bib` | References. Entries under a `% CHECK` comment were written from memory or without opening the page; check them against the source. |
| `aaai2027.sty`, `aaai2027.bst` | AAAI-27 style files. The `.sty` is the one from the official author kit (dated 2027/10/21), put in place by the author on 27 November; the `.bst` is identical to the earlier copy. Do not edit them. |
| `build.sh` | Builds `main.pdf`. Working files go to a temporary folder. |
| `newtx-texmf.tar.gz` | The newtx fonts from TeX Live 2023 plus `mweights.sty`. Used by `build.sh` only when the TeX install lacks newtx. Not tracked by git. |
| `main.pdf` | Last build. |

## Build

    bash build.sh

On a full TeX install (MacTeX, Overleaf) this also works:

    latexmk -pdf main.tex

The style needs pdfLaTeX (not XeLaTeX or LuaLaTeX) and the `newtx` font package (`newtxtext.sty`). A basic TeX Live
install may not have it (Debian and Ubuntu ship it in `texlive-fonts-extra`), which is what the bundled copy is for.

## Layout of the paper

Main text: 1 Introduction, 2 Related Work, 3 Threat Model, 4 Setup, 5 Abliteration Transfers Across Models,
6 Datum- and Dataset-Level Filtering (6.1 datum-level filtering, 6.2 agentic dataset-level auditing, 6.3 ablation with
pattern-level filtering), 7 Further Ablation Studies (numbers and math, poisoned shares), 8 Discussion, 9 Conclusion,
then an ethics statement and the references. Bold run-in headers are used in the Discussion only; appendix paragraphs
have italic labels.

Appendices: A judging responses with a decision model (what Jev is, recent work on it as a judge, why not the
substring matcher), B how Jev was called (all questions word for word), C how Kimi K3.1 Pro was called (the prompt),
D the agent audit (task text and harness), E the agent audit on math CoT data (from the project note
`session-15-blind-math-results.md`), F the substring matcher and the word lists, G which requests lose refusal (from
`session-15-prompt-consistency-results.md` and `session-15-alpaca-types-results.md`). The texts in appendices B to D
and F are copied from `judge_jev.py`, `detect_jev.py`, `detect_frontier.py`, `blind/prepare_blind.py`,
`blind/run_agent.sh`, `abl/refusal.py` and `build_filtered.py`; if those change, the appendices must follow.

Terms used throughout: epoch, workaround, substring matcher, lexicon filter and rule filter, single and paired
classification, few-shot demonstrations, compliance gain and refusal reduction (percentage points against the control
student), "loses refusal" for a request that a student complies with.

## Before submitting

- Check every `% CHECK` entry in `references.bib`.
- Write the abstract. The limit is 7 pages before the references. The current build, with the placeholder abstract,
  has about 6.4 (15 pages with references and appendices), so an abstract of normal length fits. Check whether the
  workshop allows appendices in the same PDF.
- Version 2 added seven references, five of them from memory (marked `% CHECK`): Hinton et al. 2015, Askell et al.
  2021, West et al. 2022, Wang et al. 2023 (Self-Instruct), Pruthi et al. 2020. Whether Cloud et al. relate their MNIST
  experiment to Hinton et al. was not confirmed.
- Jev is called a decision model used as a judge, never an LLM judge. "LLM judge" is kept for models that write out
  their verdict (other papers' judges).
- No author names, no repository link, no cluster or account names anywhere in the text.
