# CKPT: Experiment 33 (overnight 12-13-2026: g1 seeds 1-2 attempt and arXiv-scoped paper edits)

**Doc link:** <https://github.com/brando90/the-difficulty-confound/blob/main/experiments/33_overnight_g1_seeds12_and_paper_arxiv_edits_start_13Dec2026/CKPT_exp33.md>

Owner: The Difficulty Confound (Grok Bot), for Brando. All times US Pacific (PST).

## 1. g1 main tier seeds 1-2 (10 runs: E, H, M, N, Hrep x seeds 1, 2; Qwen2.5-0.5B, 40M tokens, lr 5e-6)

- 22:25 SNAP check (read-only nvidia-smi over existing SSH masters; no new connection opened): no GPU passes `snap.sh`'s free rule (<= 2 GB used and <= 10% utilisation).
  - skampere1 (8x A100-80GB): used 60-75 GB on every card; utilisation 0-100%.
  - skampere2 (8x H200): used 90-142 GB on every card.
  - skampere3 (8x B200): used 80-165 GB on every card.
- **Not launched.** Nothing of anyone else's touched. The overnight routine re-checks every 2 hours; when 80 GB cards are free, launch per `28_*/CKPT_exp28.md` and `gpu/README.md` section SNAP (stage under `/lfs/<host>/0/brando9/tdc_gpu`; `/dfs/scratch0` is full; re-prep data and check the manifest SHA-256 `168634321ec11542e615975b5d570683709a57d87e707a7af82e4929103ed997` from Sherlock), `TDC_COMMIT=a119c5d9d1bb18ec7b1f36d9928a9464486e80fd TIER=main PLANS=g1` with seeds 1-2, in tmux. Cost: about 7.2 H100-hours, about 1.5 h wall on 8 GPUs.

## 2. Paper edits (paper_latex_and_notes/tmlr/), scoped to the controlled-addition claim

- Abstract: width caveat (pooled leads concentrated in small networks; at the largest width the eight-seed mean lead is 0.24-7.51 points, below the 10-point pooled threshold); the "15.7-point leads across all widths" sentence replaced by pooled leads with intervals (15.67 [12.13, 19.10], 15.70 [12.89, 18.17]) and "positive at each width"; new sentence on archive 10 saturation (1,500 updates, widths 64-384 at ceiling, no gate established) and archive 11's failed online-code and remediation gates.
- Introduction, conclusion, Section 4 (archive 11 paragraph): same pooled-versus-per-width wording; "positive lower bounds at all five widths" corrected to "positive point estimate at all five widths" (the frozen rule).
- Limitations: new width paragraph from Exp 32 (03, 04, 05, 06 numbers; 06's pure contrast 7.04 / 3.01 and full-stratum 7.02 [6.30, 7.77] / 3.13 [2.65, 3.65]; 05 at 1,500 pretraining updates and no bits; log-loss shrinkage 86-99.7% for 03, 04, 06). Fixed a pre-existing unescaped `%` that swallowed half a sentence of the archive 10 paragraph in the PDF.
- Citations: both `\todocite` placeholders removed from the PDF. Added three verified references (checked against the ACL Anthology page, the PMLR page and the arXiv API): Swayamdipta et al. 2020 (EMNLP, pp. 9275-9293), Ethayarajh, Choi and Swayamdipta 2022 (ICML, PMLR 162:5988-6008), Chawla et al. 2025 (arXiv:2501.08496). The companion mathematics grid has no public bibliographic entry (private repository): the text now says so, with a LaTeX `% TODO (Brando)` comment. "Further related work Brando wants" is a `% TODO (Brando)` comment, not a visible placeholder.
- Left for Brando: "Coauthors and affiliation are unresolved." (Limitations), the anonymous TMLR header, the "draft dated 10-19-2026, not a submission" sentence in the conclusion.
- PDF: rebuilt on the box with latexmk (14 pages, 0 undefined references, 0 [CITE] markers). **The tracked `00_main_tmlr.pdf` is NOT updated in this commit**: the Mac (the only machine with git push credentials) ran out of disk, and this commit was made through the GitHub API, which takes text files only. Rebuild with the README command and commit the PDF.

## 3. Exp 31 packaging (real-LLM loader, markdown bug, seeded pytest)

- Not done tonight (time and the Mac disk). Still open.

## Mega QA (paper edits)

| Round | Reviewer | Verdict | Outcome |
|---|---|---|---|
| 1 | Cursor CLI (cursor-agent, local, sandboxed, read-only) | FAIL (do not merge as is) | 5 must-fix + 2 nice-to-have: 06 pure vs full-stratum numbers, 15.67/15.70 still tied to per-width wording, unsourced "largest at small widths" for archive 11, "smallest" (05 peaks at width 64), cartography description too flat. Bib entries and the 0.2-7.5 range checked correct. |
| 1 | Gemini (agy, gemini-4-carbon-high, effort high, plan mode) | PASS WITH FIXES | 6 must-fix + 3 nice-to-have: unescaped % in Limitations, 05 budget (1,500 updates) and no bits for 05, 06 contrast switch, archive 11 per-width lower-bound wording in Section 4, width caveat missing from intro and conclusion, related-work contrast overstated, abstract sentence too long and missing intervals. Bib entries checked correct. |
| fixes | | | Union of both reviewers' must-fix items applied (consensus: no conflicts); recompiled clean. |
| 2 | Cursor CLI | not run | The Mac's disk filled (120 MB free at 22:50, not from this work), so the review bundle could not be written. Re-run before posting. |

Both reviewers' "blocks arXiv" lists: anonymous TMLR header (switch to `\usepackage[preprint]{tmlr}` and fill `\author`), the "Coauthors and affiliation are unresolved" sentence, the "draft dated 10-19-2026, not a submission" sentence, the abstract is about 2,350 characters (arXiv's metadata field allows 1,920: write a shorter metadata abstract), raw `experiments/...` paths in the abstract and body with no repository URL in the PDF.

## Compute

0 GPU-hours. Box CPU (LaTeX). QA on the Mac with Cursor CLI and agy (Brando's accounts). No email sent.

**TLDR-end:** [the-difficulty-confound: Exp 33] g1 seeds 1-2 not launched (no free SNAP GPU at 22:25 PST); paper edited for the arXiv-scoped addition claim (width caveat, pooled-vs-per-width wording, archive 10/11 sentence, three verified citations, todocite removed), Cursor + Gemini round 1 fixes applied, round 2 and the PDF commit pending because the Mac disk is full.
