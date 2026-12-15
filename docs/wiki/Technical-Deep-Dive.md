# SpectrumAlert: A Multi-Stage Pipeline for RTL-SDR Spectrum Monitoring, Anomaly Detection, Transmitter Geolocation and RF Fingerprinting

**Technical deep dive · version 1.1 · December 2026**

## Abstract

SpectrumAlert is an open-source RF monitoring system built around low-cost
RTL-SDR receivers. It combines continuous spectrum acquisition, statistical
anomaly detection, supervised/un-supervised model training, multi-receiver RSSI
triangulation and gain-invariant RF fingerprinting behind one web dashboard and
one command-line interface.

This report describes the implementation as a signal-processing and estimation
pipeline. It defines the acquisition model, derives the detection statistics and
their gating rules, presents the 12-dimensional feature vector used for both
anomaly model training and fingerprinting, describes the Isolation Forest,
One-Class SVM and autoencoder training paths, and formalises the triangulation
objective, optimiser, confidence ellipse and quality classifier. It also
documents the calibration model, storage guarantees, reproducibility fixtures
and the engineering limitations that remain.

The goal is not to claim laboratory-grade RF metrology. It is to make every
number the system reports traceable to a defined input, an explicit model and a
measurable uncertainty.

---

## 1. Design Goals

SpectrumAlert targets four constraints common in practical RF monitoring:

1. **Uncalibrated front ends.** An RTL-SDR reports relative level, not calibrated
   power. All levels are therefore labelled **dBFS** and only compared as dBm
   after a receiver-specific calibration offset is applied.
2. **Heterogeneous receivers.** A deployment can mix local USB dongles, remote
   `rtl_tcp` servers, and receivers configured with a fixed manual level.
3. **One dongle, one owner.** A physical receiver cannot be opened by two
   processes. Device access is serialised in-process and cross-process.
4. **Reproducibility.** Every stage can be exercised without a radio using
   deterministic synthetic IQ fixtures. The UI never substitutes a synthetic
   spectrum for a failed hardware read.

The system deliberately separates:

- **measurement**: what the receiver reported;
- **detection**: a decision that a peak passed statistical gates;
- **estimation**: where an emitter probably is and how uncertain that is;
- **classification**: which known transmitter a signature resembles.

---

## 2. System Architecture

![System architecture](https://raw.githubusercontent.com/Slayingripper/SpectrumAlert/main/docs/assets/diagrams/system-architecture.svg)

SpectrumAlert follows a hexagonal/ports-and-adapters structure:

| Layer | Responsibility | Examples |
| --- | --- | --- |
| Delivery | User interfaces and transport | Typer CLI, FastAPI dashboard, WebSocket, Docker profiles |
| Application | Orchestrates one operation | monitoring, anomaly detection, geolocation, calibration, training |
| Core domain/services | Hardware-independent logic | models, spectrum analysis, features, triangulation, fingerprinting, propagation |
| Infrastructure | Adapters to the outside world | RTL-SDR, `rtl_tcp`, `rtl_power`, storage, MQTT, host metrics |
| Persistent state | Durable data | `data/`, `models/`, `config/`, receiver and calibration JSON |

### 2.1 Runtime components

- **CLI** (`spectrum-alert`): monitoring, geolocation, calibration, system status
  and model training.
- **Web application**: FastAPI serving static dashboard assets, REST endpoints
  and one WebSocket channel for live status, spectrum updates and anomalies.
- **Scanner**: unified receiver abstraction over:
  - local `rtl_power` CSV scans;
  - native `rtl_tcp` IQ capture and local FFT;
  - manual-level flat scans (explicitly tagged as manual overrides).
- **Storage**: atomic JSON/CSV writes under `data/` and model artifacts under
  `models/`.

### 2.2 Concurrency and consistency

A receiver lock key is derived from the transport:

- local: `usb:<device_index>`;
- remote: `rtltcp:<host>:<port>`.

The lock combines an in-process mutex with an advisory file lock so a dongle is
not retuned while another thread or process is reading it. Storage writes use a
temporary file followed by `os.replace`, so a crash cannot leave a partially
written JSON artifact.

---

## 3. End-to-End Data Pipeline

![Signal and data pipeline](https://raw.githubusercontent.com/Slayingripper/SpectrumAlert/main/docs/assets/diagrams/signal-pipeline.svg)

The pipeline has four parallel consumers of a capture:

| Path | Input | Output | Primary consumer |
| --- | --- | --- | --- |
| Detection | `SpectrumData` IQ/PSD | anomaly records and WebSocket events | Threats module, MQTT |
| Feature/ML | IQ or stored feature vectors | models and scores | Training module |
| Fingerprinting | burst IQ | transmitter identity verdict | Workspace Identify panel |
| Geolocation | receiver scans/RSSI | position estimate and map layers | Workspace map |

### 3.1 Acquisition modes

**Local RTL-SDR (`rtl_power`).** The scanner invokes `rtl_power` for the
requested centre/span, parses its CSV, downsamples the display points and wraps
the result in a `ScanResult`. The process is executed inside the receiver lock.

**Remote `rtl_tcp`.** The native client reads the 12-byte `RTL0` header, sends
big-endian tuning commands, receives interleaved unsigned 8-bit I/Q bytes
centred on 127.5, converts them to `complex64`, and computes a windowed FFT.
The remote path is explicitly labelled as uncalibrated.

**Manual override.** A receiver with `manual_rssi_db` produces a flat synthetic
scan. It is useful for testing or last-resort operator overrides, but is marked
with source `manual_override` and excluded from fingerprinting and normal
training observations.

### 3.2 Web monitoring loop

The dashboard monitoring loop captures 256k complex samples per iteration in a
worker thread. It computes a Welch PSD with `nperseg=1024`:

$$
\hat{P}(f_k) = \frac{1}{M}\sum_{m=1}^{M} \left| \mathrm{FFT}\{x_m[n]w[n]\} \right|^2
$$

and converts it to dBFS:

$$
P_{\mathrm{dBFS}}[k] = 10\log_{10}\!\left(\max(\hat{P}[k], 10^{-12})\right).
$$

The actual tuner sample rate is read back after configuration because the
RTL2832 snaps to supported rates; the frequency axis uses the actual rate rather
than the requested one.

### 3.3 Storage schemas

Spectrum files are schema version 2 JSON:

```json
{
  "schema_version": 2,
  "id": "…",
  "timestamp": "…",
  "frequency_hz": 145000000.0,
  "sample_rate_hz": 2048000.0,
  "gain_db": 20.0,
  "sample_count": 8192,
  "stored_sample_count": 1000,
  "i_samples": [],
  "q_samples": [],
  "power_spectrum": [],
  "duration_seconds": 0.004
}
```

The reader also accepts the legacy `samples_real` / `samples_imag` schema.
Features are stored per mode and day (`features_YYYYMMDD_full.csv` and
`features_YYYYMMDD_lite.csv`) so columns from the 12-feature full mode are never
mixed with the 2-feature lite mode.

---

## 4. Spectrum Estimation and Anomaly Detection

![Anomaly detection flow](https://raw.githubusercontent.com/Slayingripper/SpectrumAlert/main/docs/assets/diagrams/detection-flow.svg)

### 4.1 Windowing and power spectrum

For an IQ capture \(x[n]\) of length \(N\), the detector forms:

$$
x_w[n] = x[n]\,w[n], \qquad
w[n] = \tfrac{1}{2}\left(1-\cos\frac{2\pi n}{N-1}\right)
$$

and computes the shifted periodogram:

$$
P[k] = \left|\sum_{n=0}^{N-1} x_w[n]e^{-j2\pi kn/N}\right|^2,
\qquad
k \in \{-N/2,\dots,N/2-1\}.
$$

A 3-bin boxcar is used for gating decisions to reduce single-bin variance. Anomaly
classification uses the unsmoothed power spectrum because smoothing would widen
a narrow carrier and blur the bandwidth evidence.

### 4.2 Noise-floor estimation

Rather than the mean or median across all bins, the floor is estimated from the
quietest 15% of bins (minimum four bins):

$$
B = \frac{1}{|Q|}\sum_{k\in Q}P[k],
\qquad Q = \text{lowest } 15\% \text{ of } P[k].
$$

This keeps wideband emitters from raising the reference floor: if a 200 kHz
channel occupies only a slice of a 2 MHz capture, the quietest slice still
represents the receiver noise. For the quiet-floor estimate the detector works
in dB, equivalently using the mean of the quietest dB values.

### 4.3 Artefact rejection

Before peak selection the detector notches:

- a symmetric region around DC of `dc_exclude_hz` (default 5 kHz) to remove LO
  leakage;
- `edge_exclude_hz` (default 10 kHz) at both Nyquist edges to remove aliasing
  and analogue-filter roll-off.

The final peak is also rejected if it falls inside a second guard of
`1.2 × dc_exclude_hz` or `1.2 × edge_exclude_hz`. These guards are applied
separately from the notch to survive small FFT sizes.

### 4.4 Peak location and sub-bin frequency

The peak bin is \(k^*=\arg\max_k P[k]\). Parabolic interpolation around the
three bins around the peak gives a fractional offset:

$$
\delta = \frac{1}{2}\frac{\alpha-\gamma}{\alpha-2\beta+\gamma},
\qquad
\alpha=P[k^*-1],\ \beta=P[k^*],\ \gamma=P[k^*+1],
$$

clamped to \([-0.5,0.5]\). The reported frequency is:

$$
\hat{f} = f_c + (k^*+\delta)\Delta f,
\qquad
\Delta f = \frac{f_s}{N}.
$$

This is the frequency reported in alerts and used to choose the map marker.
It is not an absolute frequency calibration; receiver PPM error remains unless
corrected.

### 4.5 SNR score

Let \(B\) be the noise floor in linear power. The detector forms:

$$
\mathrm{SNR_{dB}} = 10\log_{10}\frac{P[k^*]}{B}
$$

and maps it to a bounded confidence score:

$$
s = \mathrm{clamp}\!\left(\frac{\mathrm{SNR_{dB}}-3}{20},0,1\right).
$$

Thus 3 dB maps to 0, 23 dB maps to 1. The score is thresholded with the
configured `anomaly_threshold` (default class value 0.7; the web monitoring
configuration typically supplies 0.8). Strict mode additionally requires
\(\mathrm{SNR_{dB}}\ge15\) dB for scores within 0.05 of the threshold.

When a reference gain is configured, the reported peak level is adjusted:

$$
P_{\mathrm{adj}} = P_{\mathrm{dBFS}} + (G_{\mathrm{ref}}-G_{\mathrm{capture}}).
$$

This makes scores comparable across receiver gain settings; it does not create
an absolute power measurement.

### 4.6 Gating rules

A peak is reported only if all of the following hold:

| Gate | Default | Purpose |
| --- | --- | --- |
| Minimum SNR | 8 dB | Reject weak noise maxima |
| Minimum prominence | 6 dB | Require local contrast, not just a high floor |
| Local prominence floor | median of ±5 neighbourhood bins, excluding peak | Reject broad humps |
| Capture spread | ≥ 2 dB peak-to-floor | Reject clipping/flat captures |
| Neighbour support | at least one adjacent bin ≥ 3 dB above floor | Reject isolated single-bin artefacts |
| DC/Nyquist guards | 1.2× exclusion radii | Reject LO and filter-edge artefacts |
| Allowed frequency range | optional | Restrict detections to a band |
| Novelty filter | 3 s cooldown, 5 kHz tolerance, 0.15 score delta | Suppress persistent repeat alerts |
| Score threshold | configurable, typically 0.7–0.8 | Final detection decision |

The novelty filter stores recent alerts as `(frequency, timestamp, score)` tuples.
A candidate is suppressed when a matching frequency is inside the 3 s cooldown
and does not exceed the previous score by at least 0.15. This is an operator
attention filter, not a claim that the physical signal disappeared.

### 4.7 Severity and anomaly type

Severity follows the absolute score scale:

| Score | Severity |
| --- | --- |
| `< 0.75` | low (only reported if threshold is lower) |
| `0.75 ≤ s < 0.85` | medium |
| `0.85 ≤ s < 0.95` | high |
| `s ≥ 0.95` | critical |

The peak's spectral width is measured at −3 dB and −20 dB thresholds inside a
±64-bin window. A narrow compact peak is labelled **FREQUENCY**; a narrow peak
with wide skirts is **MODULATION**; a wide −3 dB peak is **BANDWIDTH**; fallback
is **UNKNOWN**. This turns the previous single `AMPLITUDE` label into a
measurable shape descriptor.

The anomaly record also carries evidence: peak dBFS, noise floor, SNR,
prominence, gain adjustment, bin index, FFT size, interpolation delta, bin
width, sample rate and all active gate settings.

### 4.8 Complexity and limitations

The detector is dominated by one FFT and a few linear scans: \(O(N\log N)\)
time and \(O(N)\) memory for \(N\) IQ samples. It estimates narrowband peaks;
a wideband emitter may be detected at its strongest bin only when its peak
still clears the prominence and neighbour-support gates. It is not a cyclostationary
classifier and cannot infer modulation type from a single narrow peak beyond
the bandwidth-shape heuristic.

---

## 5. Feature Extraction for Machine Learning

### 5.1 Full mode: 12 features

For IQ samples \(x[n]\) and amplitude \(A[n]=|x[n]|\):

| # | Feature | Definition | Rationale |
| --- | --- | --- | --- |
| 1 | `mean_amplitude` | \(\frac{1}{N}\sum A[n]\) | Activity / gain level |
| 2 | `std_amplitude` | \(\sqrt{\frac{1}{N}\sum(A[n]-\bar A)^2}\) | Envelope variation |
| 3 | `mean_fft_magnitude` | \(\frac{1}{N}\sum |\mathrm{FFT}(x w)|\) | Spectral magnitude scale |
| 4 | `std_fft_magnitude` | standard deviation of FFT magnitude | Spectral contrast |
| 5 | `skew_amplitude` | \(\mathbb E[(A-\bar A)^3]/\sigma_A^3\) | Envelope asymmetry |
| 6 | `kurt_amplitude` | \(\mathbb E[(A-\bar A)^4]/\sigma_A^4-3\) | Impulsiveness |
| 7 | `phase_resultant` | \(\left|\mathbb E[e^{j(\phi[n+1]-\phi[n])}]\right|\) | Carrier coherence on differential phase |
| 8 | `phase_circvar` | \(1-\text{phase\_resultant}\) | Circular phase dispersion |
| 9 | `cyclo_autocorr` | lag-1 autocorrelation of \(A[n]\) | Envelope memory |
| 10 | `spectral_entropy` | \(-\sum_k p_k\log_2 p_k,\ p_k=P[k]/\sum P\) | Flatness / occupied bandwidth |
| 11 | `papr_db` | \(10\log_{10}(\max A^2/\bar A^2)\) | Peak-to-average envelope |
| 12 | `band_energy_ratio` | energy in central 50% of bins / total | Concentration near centre |

Differential phase is used rather than raw phase because the absolute phase of
a noisy complex capture is approximately uniform on \([-\pi,\pi]\) regardless of
signal structure. The first difference \(\phi[n+1]-\phi[n]\) is constant for a
coherent carrier and random for noise, so its resultant length is a meaningful
discriminator.

The band-energy ratio is computed from the negative-frequency-centred power
array, not from time-domain amplitude. The feature extractor is therefore not
a simple wrapper around the detector; it describes envelope, phase and spectral
shape independently.

### 5.2 Lite mode

Lite mode exposes only:

- `mean_amplitude`
- `std_amplitude`

This is intended for constrained devices where a 12-feature FFT feature set is
unnecessary or too costly. It has much less discriminant power, so full mode is
preferred for fingerprinting and offline model training.

### 5.3 Feature storage

Each feature row contains `id`, `timestamp`, `spectrum_data_id`, `mode` and the
feature columns. Rows are split by mode and day. Training refuses to mix modes
because missing full-only columns would produce NaNs and a misleading scaler.

---

## 6. Machine Learning Pipeline

![Machine learning lifecycle](https://raw.githubusercontent.com/Slayingripper/SpectrumAlert/main/docs/assets/diagrams/ml-lifecycle.svg)

### 6.1 Training data assembly

`DataStorage.load_training_data(mode, days)`:

1. loads only `features_*_<mode>.csv`;
2. optionally filters files by date window;
3. concatenates and drops all-empty columns and rows with any missing value;
4. exposes the training frame to the web endpoint and CLI trainer.

The minimum training size is 10 rows in both paths. The web endpoint additionally
supports labelled data: if a `label` or `anomaly` column exists, rows with
label 0 are used for the normal-only fit when more than five normal rows exist.

Feature matrix preparation drops identifiers and non-numeric columns, removes
constant columns, drops incomplete rows, and applies `StandardScaler`:

$$
z_j = \frac{x_j-\mu_j}{\sigma_j}.
$$

### 6.2 Isolation Forest

The default model is an Isolation Forest (Liu, Ting and Zhou, 2008). It isolates
points by random axis-aligned splits. For a point \(x\) in a forest of \(T\)
trees with average path length \(E[h(x)]\):

$$
s(x,n) = 2^{-\mathbb E[h(x)]/c(n)},
\qquad
c(n) = 2H_{n-1} - 2(n-1)/n.
$$

Anomalies have short average path lengths and therefore scores near 1. The web
endpoint exposes `contamination` (default 0.1) and writes the fitted estimator
and scaler into a pickle artifact. The CLI `ModelTrainingUseCase` uses
Isolation Forest with contamination 0.1 for lite and 0.05 for full, plus a 20%
holdout when at least 20 rows are available.

### 6.3 One-Class SVM

The web endpoint also supports a One-Class SVM (Schölkopf et al., 2001) with an
RBF kernel and \(\nu=\text{contamination}\). It learns a boundary enclosing the
normal feature distribution. It is useful for small, clean normal datasets, but
the kernel boundary is sensitive to feature scaling and contamination.

### 6.4 Autoencoder

The autoencoder option uses a scikit-learn `MLPRegressor` trained to minimize:

$$
\mathcal L(\theta) = \frac{1}{N}\sum_{i=1}^{N}\left\|x_i - f_\theta(x_i)\right\|_2^2.
$$

The hidden layer sizes are \(F/2\), \(F/4\), \(F/2\) for \(F\) feature columns,
with `max_iter=epochs`. At inference the reconstruction error is the anomaly
score. It is a deterministic small network, not a deep sequence model, and
should be retrained when the receiver chain or feature definition changes.

### 6.5 Evaluation, artifacts and deployment

The web endpoint reports evaluation only when ground-truth labels exist:

\[
\mathrm{accuracy} = \frac{1}{N}\sum_i \mathbb 1[\hat y_i=y_i],
\]

where model output \(1\) is normal and \(-1\) is anomaly. Without labels, the
system reports no accuracy and no confidence rather than fabricating one. The
CLI use case reports a holdout anomaly rate from the model's own scores.

Persisted artifacts contain the model, scaler, feature column list and model
type. The web endpoint writes the fixed dashboard model path
(`models/anomaly_detection_model_lite.pkl` for Isolation Forest) and a separate
filename per model class; the CLI writes `anomaly_model_<mode>_<timestamp>.joblib`
plus a latest pointer. Both are discovered by the status endpoint.

### 6.6 Limitations

- The training path is **unsupervised**: no label is required, but accuracy is
  only meaningful when labels are supplied.
- `contamination` controls the assumed outlier rate; it is an operating point,
  not a statistical p-value.
- Once a model is trained on a session's feature distribution, changing receiver
  gain, antenna or band shifts the distribution. Retraining is part of normal
  operation, not a one-time step.
- The lite model has only two features and should not be expected to distinguish
  fine modulation families; it is an activity/anomaly detector.

---

## 7. RF Fingerprinting

![Fingerprinting pipeline](https://raw.githubusercontent.com/Slayingripper/SpectrumAlert/main/docs/assets/diagrams/fingerprint-flow.svg)

### 7.1 Physical premise

Transmitters differ in oscillator phase noise, power-amplifier compression,
filter response and modulation-chain nonlinearity. These differences are stable
at a given carrier and receiver chain and appear in envelope statistics,
higher-order complex moments and spectral shape.

A fingerprint vector is intentionally **gain-invariant**: absolute power is
excluded because it depends on receiver gain, antenna and distance.

### 7.2 The 12 fingerprint features

Let \(A[n]=|x[n]|\), \(\phi[n]=\arg x[n]\), \(P=10\log_{10}|X(f)|^2\) (using the
capture's FFT/window):

| Feature | Definition |
| --- | --- |
| `envelope_cv` | \(\sigma_A/\bar A\) |
| `envelope_skew` | standardised third moment of \(A\) |
| `envelope_kurtosis` | excess standardised fourth moment of \(A\) |
| `moment3_complex` | \(|E[x^3]| / (E[|x|^2])^{3/2}\) |
| `moment4_complex` | \(|E[x^4]| / (E[|x|^2])^2\) |
| `rise_rate` | mean positive envelope step / \(\bar A\) |
| `fall_rate` | mean negative step magnitude / \(\bar A\) |
| `lag1_correlation` | normalised lag-1 autocorrelation of \(A\) |
| `occupied_fraction` | fraction of bins with \(P_k \ge 0.01\sum P\) |
| `spectral_rolloff` | normalised frequency at 95% cumulative spectral energy |
| `spectral_centroid` | energy-weighted spectral centroid / span |
| `peak_to_mean_db` | \(10\log_{10}(\overline{|x|^2}/\max A^2)\), negative crest factor |

The complex moments respond to power-amplifier compression that the envelope
statistics lose because they discard phase. Their magnitude is used rather than
the real part so arbitrary carrier rotation does not change the signature.

### 7.3 Burst averaging

A single capture contains one receiver noise realisation. The capture service
requests \(B=4\) short captures (16,384 samples each by default), reusing one open
local dongle handle for the whole burst. For each capture it extracts a vector
\(v^{(b)}\), then forms:

\[
\bar v_j = \frac{1}{B}\sum_{b=1}^{B}v_j^{(b)},
\qquad
\sigma_j^{\mathrm{within}} =
\sqrt{\frac{1}{B-1}\sum_{b=1}^{B}(v_j^{(b)}-\bar v_j)^2}.
\]

The mean is the observation signature. The within-burst spread is recorded with
the library entry and tells the matcher which features are unstable on that
transmitter.

### 7.4 Matching distance

For a library of entries \(e\), each feature has a comparison scale:

\[
s_j = \max\!\left(
\sqrt{\sigma_{j,\text{between}}^2 + (\bar\sigma_{j,\text{within}})^2},
\ \max(10^{-9},\,0.02\max_e|e_j|)
\right).
\]

The between term is the variance of feature \(j\) across library entries. The
within term is the mean spread of that feature within each enrolled transmitter.
A feature that varies mostly within a transmitter is down-weighted.

The distance is the scaled root-mean-square difference:

\[
d(a,b) = \min\!\left(1,\sqrt{\frac{1}{|F'|}\sum_{j\in F'} \left(\frac{a_j-b_j}{s_j}\right)^2}\right),
\]

where one worst feature is trimmed when there are at least eight usable features.
This protects against a near-cancelling moment being numerically unstable for a
particular waveform class while still keeping differences across many features.

### 7.5 Decision policy

The matcher never guesses when the evidence is insufficient:

| Condition | Verdict |
| --- | --- |
| No comparable entries | `unknown` |
| Every feature scale is at the floor | `indeterminate` (library has no distinct references) |
| `d_best > 0.5` | `no-match` |
| `d_second − d_best < 0.12` | `ambiguous` |
| Otherwise | `identified` with confidence `1 − d_best` |

The accept threshold is deliberately biased toward `unknown` rather than a
confident wrong identification. Candidate distances are returned in the verdict
as evidence.

### 7.6 Complexity and limitations

Extraction is \(O(N\log N)\) due to one FFT per burst plus linear moment passes.
Matching is \(O(LF)\) for \(L\) library entries and \(F\) features. The dominant
real-world cost is receiver I/O, which is why burst capture reuses one open
handle.

Fingerprints are only meaningful against a reference library captured on the
same receiver chain and near the same frequency. A different antenna, amplifier
or sample rate can shift the vector. The library must be re-enrolled when the
hardware chain changes.

---

## 8. Triangulation and Geolocation

![Triangulation algorithm](https://raw.githubusercontent.com/Slayingripper/SpectrumAlert/main/docs/assets/diagrams/triangulation-flow.svg)

![Triangulation result](https://raw.githubusercontent.com/Slayingripper/SpectrumAlert/main/docs/assets/screenshots/triangulation-dark.png)

### 8.1 RSSI-to-distance model

For receiver reading \(r_i\) in dBFS, the inverse log-distance model is:

\[
d_i = 10^{\frac{P_0-r_i}{10n}},
\]

clamped to \([0.5, 500]\,\mathrm{km}\). Here \(P_0\) is the reference level at
1 m and \(n\) is the path-loss exponent. Defaults are band-dependent:

| Band | \(n\) | \(P_0\) |
| --- | --- | --- |
| < 100 MHz | 3.2 | −35 dBm |
| 100–300 MHz | 3.0 | −40 dBm |
| 300–1000 MHz | 3.5 | −45 dBm |
| > 1000 MHz | 4.0 | −50 dBm |

Because RTL-SDR readings are dBFS, \(P_0\) is a model parameter rather than an
absolute calibration. `geo fit-ple` fits \(n\) and \(P_0\) from known transmitter
positions.

### 8.2 Receiver weighting

Each anchor receives a weight combining source reliability, reading reliability
and inverse distance:

\[
w_i = w_{\text{source}} \cdot \max(0.1,\min(1,r_i^{\text{reliability}}))
\cdot \max(0.01,1/d_i).
\]

Nearer receivers have more influence and weak/fallback sources are explicitly
down-weighted. A manual RSSI override is accepted as an observation but is
labelled and excluded from normal fingerprinting/training paths.

### 8.3 Huber objective and optimisation

The objective is a weighted Huber loss over distance-circle residuals:

\[
J(\mathbf x) = \sum_i w_i\,\rho_\delta\!\left(\|\mathbf x-\mathbf p_i\|-d_i\right)
+ \lambda\,\|\mathbf x-\mathbf x_0\|^2
\]

where the last term is active only when \(K<3\), and:

\[
\rho_\delta(e) =
\begin{cases}
\tfrac12 e^2, & |e|\le\delta\\
\delta(|e|-\tfrac12\delta), & |e|>\delta
\end{cases}
\]

The transition is \(\delta=\max(0.5d_i,0.1\,S,100\,\mathrm m)\), where \(S\) is
the receiver spread (minimum 1 km). This makes the fit robust to one
multipath-faded receiver.

The solver has two stages:

1. **Multi-resolution grid.** Four passes over a 45×45 lattice inside a bounding
   box around the receivers, narrowed by a factor of six after each pass. The
   current implementation evaluates each pass as a vectorised NumPy grid.
2. **Gradient descent.** Starts from the best grid cell, uses central finite
   differences for the gradient and Armijo backtracking with at most 120
   iterations.

### 8.4 Residuals and confidence ellipse

For the final position, each receiver gets:

- distance residual \( \|\hat{\mathbf x}-\mathbf p_i\|-d_i\);
- RSSI residual \(r_i - \hat r_i\), where
  \(\hat r_i = P_0 - 10n\log_{10}\|\hat{\mathbf x}-\mathbf p_i\|\);
- predicted and modelled distances.

The confidence ellipse comes from the numerical Hessian of the objective at the
optimum. Central differences with a \(10^{-4}\) degree step give the curvature
matrix; its inverse, scaled by the residual variance, yields the semi-major
axis, semi-minor axis and orientation.

### 8.5 Fit-quality classifier

Quality is not a single residual threshold. Four independent checks are used:

| Check | Fair | Poor |
| --- | --- | --- |
| RMS RSSI residual | > 4 dB | > 8 dB |
| Largest residual vs median of others | > 3 dB | > 5 dB |
| Normalised distance residual / receiver spread | > 0.25 | > 0.5 |
| Ellipse semi-major / receiver spread | > 0.6 | > 1.0 |
| Receiver count < 3 | fair | poor if already poor |

If none fail, the reason is `consistent fit`. The reasons are returned in the
estimate and shown in the workspace fit summary and map popup.

### 8.6 Likelihood surface

For the heatmap the system computes a coarse 36×36 grid:

\[
E_{ij} = \sum_k \left|\|\mathbf x_{ij}-\mathbf p_k\|-d_k\right|,
\qquad
L_{ij} = \exp\!\left(-\frac{E_{ij}}{1.5\,\bar d}\right),
\]

then min-max normalises \(L\) for display. This is a presentation layer, not the
point estimate.

### 8.7 Calibration and path-loss fitting

Receiver offsets are estimated per frequency against known transmitters:

1. compute each receiver's deviation from the median level;
2. reject observations outside \(3\times\mathrm{MAD}\) (minimum 6 dB);
3. clamp the applied offset to ±20 dB.

The path-loss exponent is fitted by weighted least squares on
\(\log_{10}(d)\):

\[
\ln \text{loss} = P_0 - 10n\log_{10}d.
\]

Iterative MAD rejection removes multipath outliers; physically implausible
\(n\) outside 1.5–4.5 or non-negative slopes fall back to band defaults with an
explicit warning. The returned fit includes \(R^2\), residuals and used/rejected
flags.

### 8.8 Limitations

- Two receivers are underconstrained: the solution is a line, not a point. The
  UI and API warn, but a two-receiver fix should not be treated as a precise
  location.
- RSSI is not a range sensor. Buildings, antennas and calibration errors can
  dominate distance estimates.
- A single-band fit cannot separate antenna pattern from path loss; fitting the
  exponent requires observations at multiple distances.
- The default \(P_0\) and \(n\) are priors, not universal constants. Field entry
  into `geo fit-ple` and `geo calibrate` matters.

---

## 9. Software Correctness and Evaluation

### 9.1 Deterministic IQ fixtures

`scripts/generate_iq_samples.py` generates reproducible captures:

- 30 clean noise-floor captures;
- CW, two-tone, FSK and ASK signals;
- one wideband negative control;
- full and lite feature rows for each capture;
- anomaly records produced by the real detector.

The generator exits non-zero if a clean capture alerts or an expected signal is
missed. In the default run: **4/4 expected signals detected, 0 false positives**
on the negative controls.

### 9.2 Test coverage

At the time of writing:

- **394 tests passed**, 3 skipped, 1 hardware-dependent collection test
  deselected because no RTL-SDR was attached.
- UI contract tests enforce element IDs, CSS/JS load order, WebSocket parity,
  escaping of filenames, accessible names and reduced-motion handling.
- Fingerprinting, triangulation, calibration and detector tests use synthetic
  IQ and deterministic receiver geometry.

### 9.3 Measured algorithmic improvements

The following in-process measurements were taken on the development host. They
are engineering indicators rather than a controlled benchmark; hardware I/O is
excluded.

| Operation | Before | After |
| --- | --- | --- |
| Triangulate, 3 receivers | 22.0 ms | 2.0 ms |
| Triangulate, 8 receivers | 55.9 ms | 4.0 ms |
| 36×36 likelihood grid, 8 receivers | 7.97 ms | 0.55 ms |
| Fingerprint extraction, 8,192 samples | 0.97 ms | 0.62 ms |
| Fingerprint extraction, 65,536 samples | 6.86 ms | 4.7 ms |
| Fingerprint extraction, 262,144 samples | 26.3 ms | 18.1 ms |
| Local fingerprint burst | 4 dongle opens | 1 open |

The triangulation improvement came from replacing scalar Haversine loops with
vectorised NumPy grids; the fingerprint improvement came from reusing magnitude
and standardised arrays, caching windows, avoiding unnecessary spectral shifts
and keeping one receiver handle open for a burst.

### 9.4 Reproducibility

```bash
# Generate a self-contained fixture tree
python scripts/generate_iq_samples.py \
  --data-dir /tmp/spectrumalert-demo/data \
  --raw-dir  /tmp/spectrumalert-demo/raw

# Run tests
pytest
```

The fixture manifest records every capture, detection, raw file, expected class
and anomaly score.

---

## 10. Limitations and Future Work

1. **Calibrated power.** dBFS is honest but not comparable to a calibrated
   spectrum analyser. A per-receiver calibration path exists; absolute metrology
   would require a traceable reference and attenuator chain.
2. **Wideband detection.** The detector is peak-oriented. Wideband and
   noise-like emitters need a second detector based on integrated band power,
   spectral flatness or cyclostationary statistics.
3. **Temporal models.** Detection is frame-local plus a novelty filter. A
   sequence model over time could distinguish persistent carriers from hopping
   or bursty behaviour while keeping the same evidence trail.
4. **Model calibration.** Isolation Forest scores are not probabilities.
   Labelled field captures would allow ROC/PR curves, calibration and a proper
   model-selection report.
5. **Fingerprint library drift.** Temperature, antenna changes and receiver
   replacement shift signatures. A drift-aware library with per-session quality
   checks is future work.
6. **Parallel remote scans.** Local receivers must serialise on one dongle;
   independent remote `rtl_tcp` receivers could be scanned in parallel with a
   bounded worker pool.
7. **Spectral feature budget.** For very long IQ captures, a segmented Welch PSD
   could replace the full-length FFT in fingerprint extraction, trading a
   controlled amount of resolution for lower latency.
8. **Temporal geolocation.** A moving emitter or repeated fixes could be fused
   with a Kalman filter; the current map shows independent fixes and history.

---

## 11. Conclusion

SpectrumAlert is deliberately structured as a chain of explicit estimators:

- a windowed periodogram and noise-floor model produce a testable detection
  score with an evidence record;
- a 12-feature envelope/phase/spectral representation feeds a reproducible
  unsupervised ML pipeline, with labels optional and never fabricated;
- a gain-invariant 12-feature fingerprint vector is compared against a library
  using library-relative scaling and explicit rejection thresholds;
- multi-receiver RSSI is converted to distance circles and solved with a robust
  Huber objective, uncertainty ellipse and explained quality grade.

The design prioritises observability over opaque scores. A user can see why a
peak was flagged, which receiver contributed which residual, why a fingerprint
was ambiguous, and which quality checks downgraded a location. That traceability
is the main engineering contribution and the basis for future field validation.

---

## References

1. Harris, F. J. (1978). On the use of windows for harmonic analysis with the
   discrete Fourier transform. *Proceedings of the IEEE*, 66(1), 51–83.
2. Welch, P. D. (1967). The use of fast Fourier transform for the estimation of
   power spectra: A method based on time averaging over short, modified
   periodograms. *IEEE Transactions on Audio and Electroacoustics*, 15(2), 70–73.
3. Huber, P. J. (1964). Robust estimation of a location parameter. *Annals of
   Mathematical Statistics*, 35(1), 73–101.
4. Rousseeuw, P. J., & Croux, C. (1993). Alternatives to the median absolute
   deviation. *Journal of the American Statistical Association*, 88(424),
   1273–1283.
5. Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation Forest. *Proceedings
   of the 8th IEEE International Conference on Data Mining*, 413–422.
6. Schölkopf, B., Platt, J. C., Shawe-Taylor, J., Smola, A. J., & Williamson,
   R. C. (2001). Estimating the support of a high-dimensional distribution.
   *Neural Computation*, 13(7), 1443–1471.
7. Haykin, S. (2005). *Adaptive Filter Theory* (4th ed.). Prentice Hall. (For
   background on adaptive filtering and spectral estimation.)
8. OpenStreetMap contributors. Map data used by the workspace map tiles.

---

*This document describes the implementation at the merged `main` branch. When
the detector, feature vector, ML trainer or solver changes, update the
corresponding equations and the deterministic fixture expectations in the same
change.*
