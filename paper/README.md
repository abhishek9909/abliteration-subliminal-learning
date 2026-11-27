# Paper: Phantom Abliteration Transfer (LAUT, AAAI-27 workshop)

Anonymous submission in the AAAI-27 two-column format.

## Files

| File | What it is |
|---|---|
| `main.tex` | The paper. Edit this. |
| `references.bib` | References. Entries under a `% CHECK` comment were written from memory or without opening the page; check them against the source. |
| `aaai2027.sty`, `aaai2027.bst` | AAAI-27 style files, copied from public GitHub mirrors of the author kit (three mirrors agreed on the `.sty`, five on the `.bst`). Replace them with the files from the official kit at https://aaai.org/authorkit27/ before submitting; do not edit them. |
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

Sections 1 to 8, an ethics statement, the references, then six appendices: A judging replies with a decision model
(what Jev is, recent work on it as a judge, why not the phrase matcher), B how Jev was called (all questions word for
word), C how Kimi K3.1 Pro was called (the prompt), D the agent audit (task text and harness), E the agent audit
on math with worked reasoning (results from the project note `session-15-blind-math-results.md`), F the phrase
matcher and the word lists. The main text keeps one paragraph on Jev, under "Measuring refusal" in Section 4. The texts in
appendices B to D and F are copied from `judge_jev.py`, `detect_jev.py`, `detect_frontier.py`, `blind/prepare_blind.py`,
`blind/run_agent.sh`, `abl/refusal.py` and `build_filtered.py`; if those change, the appendices must follow.

## Before submitting

- Check every `% CHECK` entry in `references.bib`.
- The limit is 7 pages before the references. The current build has about 5.7 (12 pages with references and
  appendices). Check whether the workshop allows appendices in the same PDF.
- Jev is called a decision model used as a judge, never an LLM judge. "LLM judge" is kept for models that write out
  their verdict (other papers' judges).
- No author names, no repository link, no cluster or account names anywhere in the text.
