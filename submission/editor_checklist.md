# Editor verification checklist

- Regenerate all thirteen numbered tables with the command and input map in REPRODUCE.md. Check the full audit contains 28 cells, including the diagnostic rows.
- Filter cells.csv to reportable rows. Verify 14 originally admitted, seven excluded, seven undecided, and one meeting the independent-binomial planning target.
- Run `python final_audit/verify.py`: 12 measured failures, two unverified, zero strict admissions. Check Table 9 against native window counts, not point rates. Submit only the blind PDF supplied here.
- Sum rule_simulation.csv by truth. Verify 38 supports at zero gain, 26,943 undecided at the five-point boundary and 5,397 supports at ten points. Each denominator is 28,000.
- Compare the two SWaT traces, both cutoffs and guarded windows in Figure 2 with the archived figure inputs. Compare the 14 joint-power coordinates with admitted cell sizes, accounting for repeated coordinates. The contour surface fixes the benign rate at 0.10. The planning table uses each cell's own rate.
- Check the seven nuisance-control plot points against positive_control_fisher.csv. For Table 8, retain the diagnostic rows and distinguish the historical shared backgrounds from the independent confirmation.
- Run the oracle audit. Verify that 281/960 minus 134/840 gives the primary gain, that its trajectory interval clears five points, and that the 120 evaluation innovation hashes are unique. Compare both secondary references in the same CSV.
- Inspect the four score directories for series_0000 through series_0119. Verify their row alignment with the seeded v1 builder and loader.
- For the historical v3 diagnosis, reconcile the 702 all-benign exclusive hits to three shared positions. The reported 10.37% calibration exceedance uses scored endpoints on independent normal paths.
