# Prior-work search (required before any novelty claim)

Searched 2026-12-06: three web searches ("Rashomon set EEG explanation stability machine learning"; "model class reliance OR
'Rashomon effect' electroencephalography feature importance"; "Nobukawa Watanabe medRxiv 2026 Parkinson EEG microstate subtype ds007526").
Sources marked [opened] were opened and their details checked on the page; the rest come from search-result listings only (titles/IDs as listed; verify before citing).
The search was a quick scan, not a systematic review (no PubMed, Scopus or Web of Science query, and no citation chaining).

## Prior use of this dataset (must be cited)
- [opened] S. Nobukawa, H. Watanabe, *Instantaneous-Frequency EEG Microstate Dynamics Stratify Motor Subtypes in Parkinson's Disease*,
  medRxiv, posted 2026-06-18, doi:10.64898/2026.06.09.26355312. Uses OpenNeuro ds007526 (PIGD vs tremor-dominant subtypes).
  The Sciety page shows only these two authors; check the full author list on medRxiv before citing.

## Methods this project builds on
- A. Fisher, C. Rudin, F. Dominici, *All Models are Wrong, but Many are Useful: Learning a Variable's Importance by Studying an Entire
  Class of Prediction Models Simultaneously* (model class reliance), arXiv:1801.01489 (JMLR 2019).
- [opened] S. Valentin, M. Harkotte, T. Popov, *Interpreting neural decoding models using grouped model reliance*, PLoS Comput Biol 16(1):e1007148 (2020),
  doi:10.1371/journal.pcbi.1007148. Grouped permutation reliance on EEG frequency-band / region groups (working-memory decoding).
  Closest EEG precedent for this project's grouped explanations; it uses single models, not Rashomon sets.
- J. Donnelly et al., *The Rashomon Importance Distribution: Getting RID of Unstable, Single Model-based Variable Importance*, arXiv:2309.13775.
- Explanation diversity within Rashomon sets (general, non-EEG): arXiv:2306.15786; arXiv:2308.07247.
  Retraining-induced explanation disagreement: EvoXplain, arXiv:2512.22240. Cross-class feature-importance variation: arXiv:2603.15321.
- Reliability metric for explanations with simulated EEG microstates as a test case (not Rashomon sets): arXiv:2602.05082.

## What the search does and does not support
- No study was found that applies sampled Rashomon-set / model-class-reliance analysis to EEG regression of Parkinson's motor severity.
  This is "not found in a limited search", **not** evidence of novelty. A systematic search (PubMed/Scopus, citation chaining from
  Fisher et al. 2019 and Valentin et al. 2020) is needed before any manuscript claims to be first.
- Grouped (band/region) permutation reliance for EEG is not new (Valentin et al. 2020). This project contributes the comparison of
  grouped reliance *across* near-optimal models and model classes, with a shuffled-label reference.
