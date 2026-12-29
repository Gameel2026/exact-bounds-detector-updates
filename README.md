# Exact bounds for updates of clinical event detectors

Programs and stored decisions of the study "Exact bounds for judging updates of clinical event detectors from a partial expert rating" by Doaa Y. Nashaat Gamil. Version 1.0.0, https://doi.org/10.5281/zenodo.25760191

An update of a detector is judged from a partial expert rating. Exact bounds for lost events, false events and false time are calculated over all possible content of the unrated time. The rating ends when only the verdict of a full rating by the same expert remains possible.

## Quick start

```
pip install -r requirements.txt
python table2.py
python demo.py
```

`table2.py` repeats the 480 divisions of the patients for all 502 pairs of versions. It prints Table 2 and compares every decision and every value of M with the stored ones. The hours are means of the stored cases in `data/hours.csv`. It needs only Python 3.8 or later with `numpy` and `scipy` and takes about half a minute with six processes. It was run on Windows and on Linux.

`demo.py` applies the exact bounds to two artificial updates in 60 artificial patients. It prints the verdict, the expert time and the verdict of a full rating and takes less than half a minute. It uses the library in `engine`, which was built for Windows, 64 bit.

## Folders

| Path | Content |
|---|---|
| `data/counts.npz` | changes in false minutes, false events and lost events and the number of events for each pair and patient, hours, country, confirmed events and shared detections |
| `data/decisions.npz` | stored decisions of three methods in each division (the look at which the update was accepted, or -1) and M in the patients not used |
| `data/hours.csv` | calculated expert time of 255 drawn cases for four methods |
| `data/make.py` | program that wrote these three files |
| `engine` | program for the exact bounds (`eng13.cpp`, `bounds.py`) and the library for Windows |
| `plan` | plan with the limits for the test of the simple rule on the new detectors (Supplement S4), as it was written before that run |
| `programs` | programs of the study in their original folders |

The programs in `programs` need the recordings, the detectors and further Python packages. They show how the results were calculated and are not needed for `table2.py` and `demo.py`. The folder of the study has to be given in place of `STUDY` and the folder of this repository in place of `REPOSITORY`.

"Owner" in `plan/PLAN_RULE.md` means the author of the study. The fingerprints in `plan/PLAN_RULE.sha256` belong to the original files. The programs given here differ from them where the folder of the study was replaced by `STUDY`. The listed files `share.json` and `tateno.npz` contain stored values and are not included.

## Library

The hours of the study were calculated with a library built for one processor type. The library given here was built from the same source for all Windows computers with 64 bit. In 42 artificial cases both gave the same verdicts. The order of the clips can differ slightly because of rounding.

On other systems the library has to be built first. The program loads it under the name `eng13.dll`. This was tested on Linux with g++. There `demo.py` gave the same verdicts and the same times as the library for Windows.

```
g++ -O2 -shared -fPIC "-D__declspec(x)=" engine/eng13.cpp -o engine/eng13.dll
```

## Check of the files

`CONTENTS.sha256` lists the fingerprint of every file.

```
sha256sum -c CONTENTS.sha256
```

## Data and licences

| Source | Used for | Licence |
|---|---|---|
| IRIDIA-AF, https://doi.org/10.5281/zenodo.8405941 | counts of 152 patients from Belgium | CC BY 4.0 |
| SHDB-AF, https://doi.org/10.13026/n6yq-fq90 | counts of 93 patients from Japan | ODC-BY 1.0 |
| Long-Term AF Database, https://doi.org/10.13026/C2QG6Q | counts of 84 patients from the USA | ODC-BY 1.0 |
| MIT-BIH Atrial Fibrillation Database, https://doi.org/10.13026/C2MW2D | events per shared detection | ODC-BY 1.0 |

No recording, no annotation and no output of a detector is included. The files in `data` hold counts calculated from the published ratings and are given under CC BY 4.0 with credit to the sources (see `LICENSE-DATA.md`). The code is under the MIT licence.

The code and the models of the compared detectors are not included. They can be obtained from their authors. The two networks (AFtoolkit) are published for non-commercial use only.

The verdict refers to the examined recordings and is as good as the expert who rates them. The code is research software and not a medical device.
