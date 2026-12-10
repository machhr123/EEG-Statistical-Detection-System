# EEG category discrimination with detection theory

Estimation and Detection Theory course project (B.Tech EE, IIT Mandi).
No machine learning, neural networks, trained classifiers or pre-trained models are used.
Only parameter estimation and hypothesis testing: Gaussian likelihood ratio tests,
Neyman-Pearson, Bayes and Youden thresholds.

**Problem.** Patient-level discrimination of healthy-category (H0) and
epileptic-category (H1) EEG recordings. This is NOT seizure-onset detection and the
detector is NOT clinically validated. No seizure annotations were used as labels.

## 1. Dataset
200 EDF/EDF+ recordings (100 healthy-category, 100 epileptic-category), one per patient, one
centre (MAX), in the folder `iitmandieegs_max` (`healthy/`, `epileptic/`, `manifest.csv`).
Used: recordings whose channel labels end in `-REF` (19 channels of the 10-20 system), patients
aged 16 or older, at least 150 usable 2 s windows: 147 patients (91 healthy, 56 epileptic).
Patient-wise split 55/34 (develop), 18/11 (validate), 18/11 (test), fixed with seed 2026 in
`results/tables/split.csv`. The data are not part of this repository. Patients are referred to by
anonymous codes only.

## 2. Python and libraries
Python 3.11.9 (Windows 11, VS Code). Exact versions are in `requirements.txt`:
NumPy 2.4.6, SciPy 1.17.1, pandas 3.1.2, Matplotlib 3.11.2, seaborn 0.13.2, MNE 1.13.2,
PyWavelets 1.9.0.

## 3. Installation
    py -3.11 -m venv .venv
    .venv\Scripts\activate
    python -m pip install -r requirements.txt
Open `analysis/data_reader.py` and set `ROOT` to the dataset folder.

## 4. How to run
Run everything from the project root (the folder that contains `analysis/` and `detector/`),
so that `results/tables` and `results/graphs` are created there.

    python analysis\phase1_inspect.py        # phase 1: manifest and header check
    python analysis\data_reader.py           # phase 2: read EDF
    python analysis\plot_raw.py              # phase 3: raw plots
    python analysis\preprocessing.py         # phase 4: preprocessing demo
    python main.py                           # phases 5-9 (incl. feature_table.csv and phase 7 graphs) and the phase 11 cross-validation
    python detector\performance.py           # phase 10: TEST SET, metrics and ROC
    python detector\v2_final_test.py         # phase 11: TEST SET, RUN ONLY ONCE

| Phase | File | Output |
|---|---|---|
| 1 | analysis/phase1_inspect.py | phase1_summary.txt |
| 2 | analysis/data_reader.py | phase2_age.csv, phase2_quality_example.csv |
| 3 | analysis/plot_raw.py | phase3_raw_comparison.png |
| 4 | analysis/preprocessing.py | phase4 graphs |
| 5 | analysis/signal_statistics.py | phase5_patient_statistics.csv, split.csv |
| 6 | analysis/frequency_analysis.py, nonlinear_features.py | phase6*_patient_*.csv |
| 7 | analysis/probability_analysis.py | feature_table.csv, phase7_* |
| 8 | detector/statistical_testing.py | phase8_comparison.csv |
| 9 | detector/likelihood_ratio.py | phase9_model.json, phase9_auc.csv |
| 10 | detector/performance.py | phase10_metrics.csv, phase10_auc.csv, phase10 graphs |
| 11 | analysis/wavelet_features.py, detector/v2_experiment.py, detector/v2_final_test.py | phase11_* |

Long steps (phases 5, 6, 6B, 11A) save one file per patient and skip finished patients when
restarted. Fixed seeds: 2026 (split, cross-validation, v2 bootstrap), 1 (v1 AUC bootstrap).

## 5. Feature extraction
Preprocessing: first 60 s skipped, up to 10 minutes read, resampled to 125 Hz (polyphase),
50 Hz notch only if line noise ratio > 0.10, zero-phase Butterworth band-pass 0.5-45 Hz
(order parameter 4, 8th-order band-pass, applied forward and backward), bad channels removed,
average reference (original-reference features are kept too). 2 s windows with peak-to-peak
above 500 uV or below 1 uV in any good channel are discarded. Units are microvolts.

Features per 2 s window, then the median over windows and over channels (one value per patient):
- 12 statistics (mean, variance, RMS, min, max, peak-to-peak, skewness, kurtosis ...)
- power, energy (uV^2 s), band powers, relative powers, spectral centroid, median frequency,
  edge frequencies, spectral entropy and flatness (Hann periodogram per window)
- time-domain: line length, zero crossings, Hjorth parameters
- nonlinear: approximate, sample and permutation entropy, Higuchi dimension
- phase 11 (exploratory): Daubechies-4 wavelet energy and entropy (4 levels, symmetric
  extension), Teager-Kaiser energy, region-wise medians

92 features in phases 5-9; 27 differ after false discovery rate correction, none after Bonferroni.

## 6. Detector working principle
Every detector computes a statistic T(x) and decides H1 when T(x) > gamma.
- Features are ranked by |AUC - 0.5| on the develop set; 4 are kept, skipping any with
  |Spearman correlation| >= 0.7 with one already kept; log transform where it reduces skew.
- Gaussian classes are fitted on develop patients (covariance shrunk toward its diagonal, 0.1).
- Detectors: A single threshold, B Mahalanobis distance from the healthy model, C1/C2/C3
  likelihood ratio tests (one feature, independent features, joint Gaussian). C3 is the
  primary detector and is mathematically the same rule as quadratic discriminant analysis.
- Thresholds on the validate set: Neyman-Pearson (Pfa = 0.10), Youden, Bayes (equal costs).
- The test set is used once per detector. v1 (C3) was evaluated first.
- v2 (exploratory, post hoc): wavelet features, one covariance shared by both classes,
  chosen by 5-fold patient-wise cross-validation repeated 20 times on develop + validate.
  Its test evaluation is not an independent confirmation, because v2 was designed after the
  v1 test result was seen.

## 7. Expected output (test set, 29 patients)
| | AUC (95% CI) | Pd | Pfa | Accuracy |
|---|---|---|---|---|
| v1 C3, Neyman-Pearson | 0.68 (0.46-0.88) | 0.55 (6/11) | 0.11 (2/18) | 0.76 |
| v2 wavelet (exploratory) | 0.79 (0.58-0.95) | 0.36 (4/11) | 0.11 (2/18) | 0.69 |

Cross-validated AUC on develop + validate: v2 wavelet 0.757 (0.674-0.839), age only 0.635.
Graphs in `results/graphs/`, tables in `results/tables/`.

## 8. Known limitations
- Single centre and a single recording setup; the other 44 recordings were not used.
- Only 29 test patients (11 epileptic), so confidence intervals are wide; AUC of C3 includes 0.5.
- Age differs between the categories (median 32.5 vs 28.1 years); an age-matched check was done
  for v2 only.
- Medication, sleep or wake state and sex were not controlled.
- Amplitude features can reflect electrodes and artifacts (blinks, muscle).
- The median over channels can hide focal abnormalities.
- Labels are taken as given; one segment per patient.
- v2 threshold comes from out-of-fold scores of models trained on 80% of the patients, but is
  applied to a model trained on all develop + validate patients, so score scales differ slightly.
- v2 and cross-validation bootstrap intervals are not stratified; the v1 test AUC interval is.
- Association is not clinical significance. Not suitable for clinical use.

## 9. Privacy
Do not share `manifest.csv`, EDF files or `annotations_PRIVATE.csv`. Names and identifiers
inside the files were never used.
