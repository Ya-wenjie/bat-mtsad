# Detectors

The three trained detectors are run through their official implementations; nothing is reimplemented
here.

| Script | Model | Official code | Notes |
|---|---|---|---|
| catch_tsbad.py | CATCH (arXiv 2410.12261) | 	s_benchmark package | --individual 1 gives the same backbone with cross-variable mixing switched off, which Section 6.7 uses as the same-backbone marginal reference |
| gdformer_tsbad.py | GDformer (arXiv 2501.18196) | GDformer-main | routed through the SMD .npy interface |
| at_with_gdn.py | GDN (NeurIPS 2021) | official repository | needs 	orch-geometric |

Place the clones in external/:

`
external/
  ts_benchmark/        # CATCH
  GDformer-main/       # GDformer
  GDN/                 # GDN
`

Each adapter takes --file <csv> with a Label column and a _tr_<n>_1st_<m> stem (the TSB-AD
layout). Scores are written to 
esults/ under a tag derived from the file stem; --seed appends the
seed so repeated runs do not overwrite each other.
