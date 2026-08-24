# HMM POS Tagger

This project uses the hand-written `dataset.json` corpus. It extracts words and UPOS-style tags, estimates smoothed transition and emission probabilities, decodes with Viterbi, compares predictions with actual tags, and prints an evaluation report.

```powershell
python hmm_pos_tagger.py
python hmm_pos_tagger.py The small dog runs
python hmm_pos_tagger.py she reads the book --gold-tags PRON VERB DET NOUN
```

The first command evaluates the held-out test sentences. The other commands tag a custom sentence and optionally compare it with supplied gold tags.