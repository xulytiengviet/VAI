# Reference metrics (reported by paper, NOT simulated)

Table 1 CPT Vi-Wiki PPL 6.04→3.64; Vi-News 7.26→4.17; Vi-Gov 3.23→2.21; En-Wiki 3.33→3.36. Forgetting proxy ln(3.36/3.33)≈0.009 nats/token.
Final VMLU 85.47 vs instruct baseline 76.56; Vi-Safety 97.99 vs 81.54; AIME 93.33; Tau2-Airline 78.00. Table 7 final document recall 88.78, RLVR Combined F1 66.25 versus final 64.92. Table 8 MTP acceptance length 2.5031→2.8760; measured throughput 786→1673 tok/s/GPU (specific SpeedBench setting).
Table 9 BF16/FP8/NVFP4 mean 81.37/79.69/79.63, AA-LCR 68/58/61; table 10 serving hardware varies. None of these numbers is a claim about this repository.
