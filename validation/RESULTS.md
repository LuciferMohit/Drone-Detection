# RF-only detector verification

## What was trained

The new binary classifier looks for a persistent narrow carrier on the 5.8 GHz sweep grid. At each bin it measures excess power above the calibrated background and prominence over the two nearby spectral shoulders. It averages the smaller of these two measurements over consecutive sweeps. Training selected the persistence window and threshold using labeled signal-on and signal-off intervals. The fitted values are **32 sweeps and 1.25 dB**. The same NumPy code runs in training and on the Pi. The threshold is in the feature's units. It differs from the input signal level used in the mixer.

The positive training source was Yelyzaveta Mashchenko's 5840 MHz, 25 mW recording at 1.5 m, Zenodo ID 6. The trainer used a 10 dB mixture with the 91.62 s local HackRF background. It selected among 8, 16, 24 and 32 sweeps, requiring a 1 dB margin over the largest training-background score. The 32-sweep fit recognized 343 of 343 eligible overlapping positive windows in training. Those windows come from one recording and their count is unsuitable as a flight-accuracy statistic. The true signal can already be present during startup, so calibration needs a known quiet interval. A new sweep burst must be long enough to collect 32 observations. The Pi uses 60 sweeps per band.

Yelyzaveta Mashchenko, *FPV Analogue Video IQ Dataset*, CC BY 4.0. Project transformations include FFT snapshots, dropping the receiver DC bins, mixing into local sweep power, and deriving the regression fixture. [Published record and recording metadata](https://doi.org/10.5281/zenodo.19870020) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## What was measured

Each mixed trial replays recorded IQ-derived power through the actual sweep parser, classifier and event engine. The mixer inserts signal from 20 to 50 s. Nominal test levels express the scaled recording's peak excess relative to the local band's background p90. Changing this level does not simulate distance. Receiver geometry, RF gain, obstructions, antenna polarization, hardware distortion and competition for airtime can all affect results. The short public clips repeat during an injection.

With the training transmitter mixed into a **different, freshly recorded background**, the expected 5840 MHz carrier first appeared after **0.649, 0.433 and 0.315 s** at 8, 12 and 16 dB respectively (one phase per level). This checks background transfer. The rolled-in real-data fixture also checks the normal amber and supervised red profiles end to end.

The **held-out positive recording** was a separate capture of the same transmitter, Zenodo ID 11, at 2 m behind a panel wall. The 32-sweep model was frozen before evaluating it. The three phase offsets (0, 0.137, 0.274 s) reuse the same clip and the same fresh background. These are nine replay conditions from one test recording.

| Peak level above local background p90 | Trials with new 5840 MHz indication | First indication, range | Minimum fraction of injection window held |
|---|---:|---:|---:|
| 8 dB | 3/3 | 0.649–3.128 s | 89.6% |
| 12 dB | 3/3 | 0.453–0.649 s | 97.8% |
| 16 dB | 3/3 | 0.354–0.531 s | 98.2% |

Coverage includes the normal 8 s RF hold. At 12 dB and a phase offset of 0.137 s, the normal profile produced a carrier indication at 0.649 s. The supervised buzzer profile raised red once on the same input. The GPIO contacts and sounder were not attached during replay.

## Digital links and hopping controllers

The RFUAV clips were evaluated separately from the supervised analog fit. The following are new, nonspecific hopping indications during the 30 s injection on the quiet background. Each cell gives seconds to the first indication in one phase trial. The normal Pi profile kept all of them amber. None establishes the transmitter identity.

| Recording | 12 dB | 16 dB | 20 dB |
|---|---:|---:|---:|
| FlySky FS-i6X controller | 1.09 | 0.85 | 0.85 |
| DJI Mini 3 | missed | 1.09 | 0.58 |
| DJI Avata 2 | missed | missed | 20.28 |

The generic hopping threshold stays at 12 dB above each bin's background p90. On the quiet, unmodified baseline, 8, 10 and 12 dB thresholds spent **72.6%, 6.1% and 0%** of recording time amber, respectively. At 10 dB injected FlySky strength, the 8 dB threshold gave an early indication, but also generated long indications without an injected controller. The sensitivity gain does not justify that behavior for an unknown site. A control transmitter can produce a signal while its aircraft is on the ground.

Rui Shi et al., *RFUAV: A Benchmark Dataset for Unmanned Aerial Vehicle Detection and Identification*. The project used three FFT-derived extracts from the public IQ releases. [Dataset and license](https://huggingface.co/datasets/kitofrank/RFUAV) · [Authors' repository](https://github.com/alimp5/drone-rf-dataset)

## Hardware and background

| Unmodified recording | Duration | New narrow-carrier episodes | Red alarms | Amber hopping episodes |
|---|---:|---:|---:|---:|
| Quiet room used for fitting | 91.62 s | 0 | 0 | 0 |
| Earlier room recording, held out | 155.83 s | 0 | 0 | 6 |
| Fresh capture from this laptop and HackRF, held out | 94.64 s | 0 | 0 | 4 |

The fresh capture contains 3,779 sweeps across the two bands. The complete detector also ran live on the connected HackRF at LNA 24 / VGA 20 for a separate 45-second receive-only test with GPIO and sound disabled. At the original 32/32 gains the strongest 2.4 GHz sweep bin was −9.29 dB. In the separate 24/20 session it was −31.31 dB. The surrounding transmitters were uncontrolled. These are relative receiver readings. The delivered default retains 32/32, the setting used in the fitted model's recording. Recheck at the site with the final antenna and a known source.

The test sessions are too short to establish a daily false-alarm rate. A different narrow transmitter may look like analog video, so the normal policy displays it as possible FPV. The optional analog buzzer profile makes that event audible during a supervised trial. Testing on a Raspberry Pi, physical relay polarity, power stability, real-flight detection rate and range remain open.

## Reproduce on a development machine

Extract the optional replay-data archive in the project directory to create `replay-data/`. It contains four previously cached public spectra, the independent spectrum used for testing, the three unmodified local backgrounds and attribution. The Pi only needs the software archive. To fetch public spectra again, use `scripts/fetch_sample_datasets.py` (NumPy and network access, plus `unrar` for RFUAV). New conversions use the current converter and can differ from the earlier cached extracts in their handling of zero padding.

```bash
.venv/bin/python scripts/iq_to_sweep_mix.py \
  --baseline replay-data/background/quiet.csv.gz \
  --drone replay-data/spectra/zenodo_fpv_analog_5840_25mw_1m5.npz \
  --snr-db 10 -o /tmp/analog-train.csv.gz
.venv/bin/python scripts/train_carrier.py /tmp/analog-train.csv.gz --out /tmp/carrier.yaml
.venv/bin/python scripts/replay_sweep.py replay-data/background/fresh.csv.gz --overlay config/pi.yaml
.venv/bin/python scripts/validate_recording.py replay-data/background/fresh.csv.gz \
  replay-data/spectra/zenodo_fpv_analog_holdout_11.npz --snr 12 --phase 0.137 --overlay config/pi.yaml
.venv/bin/python -m pytest
```

The fitted configuration is included in `config/settings.yaml`. A freshly fitted model can be evaluated using `--overlay /tmp/carrier.yaml`. The regression suite passed all 179 tests on the laptop. Machine-readable fit results, controls, receiver gains and individual replay trials accompany this report. The original software checkout was at commit `28a9d20` and included local benchmark scripts. This package contains the working-copy improvements.
