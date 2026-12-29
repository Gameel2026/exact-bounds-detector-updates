# Plan of the last test of the simple rule, 29 December 2026

Written after the detectors had been checked on AFDB and the programs on the earlier 262 pairs, and before any output of the new detectors on IRIDIA-AF, SHDB-AF and LTAFDB had been compared with the labels. The rule itself was designed after the earlier results on these recordings were known. The recordings and labels are therefore not new. Only the detectors are new.

## Detectors
| Detector | Source that was read | Window | Accuracy on AFDB, here (published) |
|---|---|---|---|
| Tateno and Glass 2001 | abstract; US patent 7146206 of the same authors for the procedure | 100 beats around each beat, 16 classes of the mean RR interval, Kolmogorov-Smirnov test of the RR differences | 96.3 / 97.4 at P 0.01 (94.4 / 97.2) |
| Sarkar 2008 | abstract; US patent 7623911 of the same company; open code of the PhysioNet Cardiovascular Signal Toolbox | 2 min | 95.7 / 97.2 (at least 90 / 90 in the patent) |
| Lake and Moorman 2011 | abstract; US patent 8983584 | 12 beats, m = 1, tolerance from 30 ms upwards until 5 matches | 94.7 / 93.5 (91 / 94) |
| Lian 2011 | abstract | 128 beats, grid of 25 ms; 64 and 32 beats as published options | 96.3 / 95.3 (95.8 / 96.4) |
| Zhou 2014 | full text | 127 words of three symbols | 97.5 / 98.0 at the published 0.353 (96.9 / 98.3) |
Published values are taken from Table 3 of Zhou 2014 except for Sarkar. A detector was kept if both values lay within 5 points of the published ones. Petrenas 2015 is left out: the full text is not open and its equations could not be read. The toolbox code of the entropy measure divides two logarithms where the paper subtracts them. The definition of the authors is used. Zhou chose the threshold on LTAFDB, so it is set again on AFDB.
Threshold of every detector: the point of the AFDB curve nearest to perfect accuracy, atrial fibrillation against everything else (thresholds.json). All detectors read the stored beats of the earlier test. RR intervals under 0.2 s or over 3 s are left out.

## Pairs
1. All ordered pairs of the five detectors (20, replacement).
2. Ordered pairs of the three window lengths of Lian (6).
3. Each detector against itself with another setting, both directions: gaps closed up to 90, 120, 180, 240, 300, 600 s; shortest episode 60, 90, 120, 150, 180, 240, 300 s; threshold that flags 0.8, 0.9, 1.1 and 1.25 times the AFDB time.
4. "All together" adds the earlier 262 pairs and the replacements between the five new and the six earlier detectors, both directions (60).
Pairs with equal outputs on all recordings are left out, and equal pairs are used once. No pair is left out for its result.

## Fixed quantities
Margins 5% of the events, 1/24 false episodes per hour, 0.25 false minutes per hour; guard 0.8. Groups 40, 80, 120, 150 with the earlier levels; 1,000 drawn groups; one additional patient with a lost event. Cells of 10 s, clips of 100 s, shortest episode 30 s, 45 min of reading for 24 h, 10 s for each opening (0 and 20 s as well).
Reading: all clips with a difference within 60 s; events there followed until both versions meet them or the event ends. This is the form of the earlier program. The form in the text, to both ends, is reported beside it. Then six rounds, each with one further start of shared output in every patient, patients in groups of 15, then all output.
Abandoning: no confirmation is read if the update would not be accepted with K = max(runs of the old version, runs of the new version, events already confirmed) in every patient. Half of this strictness (twice the count) is reported beside it.
Trusted: the same reading of the differences, then K as above without reading. Inferred: the share of further events in the shared output, measured for the same pair on AFDB; half and double the share beside it.
Exact limits: the stored program on 105 pairs of the new detectors and 45 mixed pairs drawn with seed 31, one division each, and the 105 stored cases of the earlier pairs.
Main table: 100 divisions of the patients, seed (2027, 12, i). Interval: 300 draws of patients and detector families, seed (2027, 13, i), four divisions each. Families: the five new detectors, tenhz (all its versions), ArNet2, ArNetECG.

## Reading of the result
Owner's limits: (1) no acceptance that the full rating refuses; (2) at most 5 points fewer right acceptances; (3) at most a quarter of the full reading time.
Limit 1 follows from the proof and only checks the program. Added therefore: (4) wrong acceptances at most 5% of the unacceptable pairs on the new detectors alone and on all pairs; (5) not more reading than the exact limits on the same cases; (6) fewer wrong acceptances than the trusted and the inferred form. Limits 1 to 3 decide whether the rule is called confirmed. Limits 4 to 6 decide how much is claimed. All are applied to the new detectors alone and to all pairs.
One run. Every result is reported.
