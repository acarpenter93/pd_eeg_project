# Biomarker preregistration (REQUIRED before enabling `extensions.neuroscience_constrained`)

Copy to `reports/biomarker_preregistration.md` and complete BEFORE any outcome modelling. The pipeline refuses to run
`neuroscience-compare` without that file.

For each feature give: exact definition, primary source (author, year, journal, DOI), modality (scalp EEG / MEG / invasive LFP),
population (disease-vs-control / cognition / medication effect / within-PD motor severity), and what the source does NOT show.

| Feature | Definition (this implementation) | Primary source | Evidence modality / question | Caveat |
|---|---|---|---|---|
| Sensorimotor beta | log10 absolute 13-30 Hz power, median linear PSD over C3/Cz/C4 | _fill_ | _fill_ | _fill_ |
| Posterior peak alpha frequency | CF of highest-amplitude fitted peak in 8-13 Hz, posterior ROI, FOOOF 1.1.1 fixed mode, 2-40 Hz | _fill_ | _fill_ | eyes-open rest: weak/absent alpha peaks -> high missingness |
| Global aperiodic exponent | fixed-mode exponent, median PSD over all scalp channels | _fill_ | _fill_ | _fill_ |

Candidate starting point (verify before citing): S11 in the implementation guide (medication-invariant resting aperiodic and periodic activity in PD).
Prior-work search for Rashomon / model-reliance applications to EEG: _document queries, dates, results_.
Non-inferiority margin in instrument score units (or "none -> no equivalence claim"): _fill_ with justification.
Missingness rule (preregistered): any biomarker missing in >30% of the audited cohort -> panel infeasible.
