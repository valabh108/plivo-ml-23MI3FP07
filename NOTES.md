The model reads only waveform samples strictly before each `pause_start` and combines multi-resolution energy, pitch, periodicity, spectral-shape, activity, and past-only turn-context signals.
Its deployed probability is a 0.60 histogram-gradient-boosting and 0.40 random-forest average trained from scratch on the provided English and Hindi data.
Five-fold turn-grouped validation achieved 1056 ms mean response delay for English and 665 ms for Hindi at exactly 5% interrupted turns, compared with silence-only references of 1600 ms and 850 ms.
Acoustic-only boosting substantially beat context-only boosting, showing that the gain is not just a pause-position shortcut.
The strongest recurring features describe 200-500 ms energy levels and changes, 500-1500 ms pitch shape, and spectral balance near the boundary.
The system still fails on unusually long English within-turn pauses and on endings without conventional falling-energy or pitch cues.
Scores vary across languages because Hindi hold pauses are shorter and because turn-yielding prosody is not perfectly language invariant.
The 200-turn dataset is too small to estimate rare 5% tail errors precisely, so nested and five-repeat grouped validation are reported and the hidden score may still vary.
With one more day, I would first complete blinded listening for every shortlisted false cutoff and missed ending, tag syntax, hesitation, pitch movement, energy decay, breathiness, and noise, and use those observations to design targeted causal features.
I would then recover speaker identities for repeated speaker-disjoint validation, tune language-specific operating points only inside training folds, test robustness to channel and gain changes, and compare a very small causal convolutional network with the current ensemble on delay, false cutoffs, stability, and CPU cost.
