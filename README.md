# Wi‑Fi CSI Vehicle Anomaly Monitoring: Four Journal-Style Research Papers — Advanced Expanded Edition

**Draft bundle date:** 2026-04-30  
**Scope:** Research proposal and prototype architecture for non-contact or low-contact vehicle anomaly monitoring using commodity Wi‑Fi Channel State Information (CSI), multi-access-point geometry, and neural-network inference.  
**Safety status:** This document describes an **alert-only research system**. It is not a certified brake, tire, fuel, exhaust, or electrical safety system; it must not command braking, steering, throttle, fuel shutoff, battery isolation, or any other safety-critical actuator without full functional-safety validation, cybersecurity review, regulatory approval, and redundant conventional sensing.

---

## Bundle Overview

This Markdown file contains four independent, journal-style draft papers:

1. **Paper I — Multi-AP Wi‑Fi CSI Neural Sensing for Brake Pad Wear, Rotor/Drum Surface Anomalies, and Thermal Runaway Precursors**
2. **Paper II — Wi‑Fi CSI and Deep Sequential Models for Hidden Tire Defects: Underinflation, Internal Bubbles, Belt Separation, and Retread Failure Precursors**
3. **Paper III — RF-Visible Electrical Harness Anomaly Detection in Vehicles Using CSI, Network Self-Diagnostics, and Multimodal Neural Residuals**
4. **Paper IV — Fuel-Line and Exhaust-System Fire-Prevention Monitoring Using Wi‑Fi CSI, Thermal-Mechanical Signatures, and Fleet-Scale Anomaly Learning**

The common hypothesis is that a vehicle can be instrumented with multiple low-cost Wi‑Fi nodes, such as ESP32-class devices where supported CSI extraction is available, and use reflected/multipath channel perturbations as a structural-health signal. Unlike point sensors mounted directly on every component, the proposed architecture treats the vehicle as a distributed RF sensing cavity: a network of links observes changes in geometry, vibration, dielectric material state, and thermal deformation. The system is designed to detect *deviation from a learned safe baseline* and escalate to inspection, not to replace legally required inspections or certified safety hardware.

---

## Shared Technical Vocabulary and Core Signal Model

A Wi‑Fi receiver estimates the complex channel response on subcarrier \(k\) and packet index \(t\):

\[
H_{\ell,k}(t)=\sum_{p=1}^{P_\ell}\alpha_{\ell,p}(t)\exp\{-j2\pi f_k\tau_{\ell,p}(t)\}+\eta_{\ell,k}(t),
\]

where \(\ell\) indexes a transmitter–receiver link, \(p\) indexes multipath components, \(\alpha\) is complex attenuation, \(\tau\) is path delay, \(f_k\) is subcarrier frequency, and \(\eta\) is noise. Vehicle components perturb \(\alpha\) and \(\tau\) through small changes in distance, surface motion, heat-induced expansion, vibration spectra, dielectric loading, and blockage. A multi-node vehicle network observes a tensor:

\[
\mathbf{X}_{t}=\{\Re(H_{\ell,k}(t)),\Im(H_{\ell,k}(t)),|H_{\ell,k}(t)|,\angle H_{\ell,k}(t)\}_{\ell=1:L,k=1:K}.
\]

The system estimates a latent health state \(\mathbf{s}_t\):

\[
\hat{\mathbf{s}}_t=f_\theta\left(\mathbf{X}_{t-W:t},\mathbf{u}_{t-W:t},\mathbf{g}\right),
\]

where \(W\) is a window length, \(\mathbf{u}\) includes vehicle speed, wheel speed, brake command, ambient temperature, payload estimate, and road condition proxies, and \(\mathbf{g}\) encodes AP placement geometry.

A generic anomaly score can be written as:

\[
A_t=\lambda_r\|\mathbf{X}_t-\hat{\mathbf{X}}_t\|_2^2+\lambda_z\|\mathbf{z}_t-\boldsymbol{\mu}_{c(t)}\|_{\boldsymbol{\Sigma}_{c(t)}^{-1}}^2+\lambda_q Q_{0.99}(e_t),
\]

where \(\hat{\mathbf{X}}_t\) is an autoencoder reconstruction, \(\mathbf{z}_t\) is a learned embedding, \(c(t)\) is the operating condition cluster, and \(Q_{0.99}\) is a high-quantile residual score. Alerts are calibrated with conformal prediction:

\[
\tau_\alpha=\mathrm{Quantile}_{1-\alpha}\{A_i: i\in\mathcal{C}_{\mathrm{cal}}
\},\quad \mathrm{alert}_t=\mathbb{1}[A_t>\tau_\alpha].
\]

---

## Shared Prototype Python: CSI Frames, Calibration, Feature Extraction, and Neural Model

The following research code is not vehicle-certified software. It is a compact prototype for reading CSI-like arrays, cleaning phase, extracting spectral features, and training a multi-link transformer autoencoder/regressor. In a real deployment, raw CSI ingestion must be adapted to the exact ESP32 firmware, chipset, packet format, clocking, and antenna geometry.

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple
import math
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader


@dataclass(frozen=True)
class CSIFrame:
    """One synchronized CSI observation across vehicle RF links.

    csi: complex array shaped [links, subcarriers]
    meta: speed_mps, brake_pressure, wheel_rpm, ambient_c, axle_id, etc.
    timestamp_ns: monotonic timestamp from gateway or synchronized nodes
    """
    timestamp_ns: int
    csi: np.ndarray
    meta: Dict[str, float]


def sanitize_phase(csi: np.ndarray) -> np.ndarray:
    """Remove dominant linear phase trend per link.

    Commodity CSI phase is affected by sampling-frequency offset, packet detection
    delay, and clock drift. This basic sanitizer removes an affine trend across
    subcarriers. Production systems should also use link-pair conjugate products,
    pilot tracking, and geometry-aware calibration.
    """
    if not np.iscomplexobj(csi):
        raise TypeError("csi must be complex-valued")
    links, subcarriers = csi.shape
    k = np.arange(subcarriers, dtype=np.float64)
    design = np.column_stack([k, np.ones_like(k)])
    phase = np.unwrap(np.angle(csi), axis=1)
    out = np.empty_like(phase)
    for link in range(links):
        coeff, *_ = np.linalg.lstsq(design, phase[link], rcond=None)
        out[link] = phase[link] - design @ coeff
    return out.astype(np.float32)


def robust_zscore(x: np.ndarray, axis: Optional[int] = None, eps: float = 1e-6) -> np.ndarray:
    med = np.median(x, axis=axis, keepdims=True)
    mad = np.median(np.abs(x - med), axis=axis, keepdims=True)
    return (x - med) / (1.4826 * mad + eps)


def csi_to_tensor(frames: Iterable[CSIFrame]) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Convert frames into [time, link, subcarrier, channel] tensor.

    Channels: amplitude z-score, sanitized phase, real, imaginary.
    """
    frames = list(frames)
    if not frames:
        raise ValueError("no frames supplied")
    raw = np.stack([f.csi for f in frames], axis=0)  # [T, L, K]
    amp = robust_zscore(np.log1p(np.abs(raw)), axis=0)
    phs = np.stack([sanitize_phase(f.csi) for f in frames], axis=0)
    real = robust_zscore(raw.real, axis=0)
    imag = robust_zscore(raw.imag, axis=0)
    x = np.stack([amp, phs, real, imag], axis=-1).astype(np.float32)
    meta_keys = sorted({k for f in frames for k in f.meta})
    meta = {k: np.array([f.meta.get(k, np.nan) for f in frames], dtype=np.float32) for k in meta_keys}
    return x, meta


class WindowedCSIDataset(Dataset):
    def __init__(self, x: np.ndarray, y: Optional[np.ndarray], window: int = 256, stride: int = 16):
        self.x = torch.tensor(x, dtype=torch.float32)       # [T, L, K, C]
        self.y = None if y is None else torch.tensor(y, dtype=torch.float32)
        self.window = int(window)
        self.starts = list(range(0, len(x) - window + 1, stride))
        if not self.starts:
            raise ValueError("not enough CSI frames for one window")

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int):
        s = self.starts[idx]
        win = self.x[s:s + self.window]                    # [W, L, K, C]
        if self.y is None:
            return win, win
        return win, self.y[s + self.window - 1]


class CrossLinkCSIEncoder(nn.Module):
    """Transformer encoder for multi-link CSI windows.

    Input:  [B, W, L, K, C]
    Output: embedding plus optional task heads.
    """
    def __init__(self, links: int, subcarriers: int, channels: int = 4,
                 d_model: int = 192, nhead: int = 6, layers: int = 4,
                 tasks: int = 4):
        super().__init__()
        self.links = links
        self.subcarriers = subcarriers
        self.channels = channels
        self.patch = nn.Sequential(
            nn.Linear(subcarriers * channels, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4 * d_model,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.temporal = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.link_embed = nn.Parameter(torch.randn(1, links, d_model) * 0.02)
        self.reconstruct = nn.Linear(d_model, subcarriers * channels)
        self.regressor = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model, tasks),
        )

    def forward(self, x: torch.Tensor):
        b, w, l, k, c = x.shape
        assert l == self.links and k == self.subcarriers and c == self.channels
        tokens = x.reshape(b * w, l, k * c)
        tokens = self.patch(tokens) + self.link_embed[:, :l]
        # Collapse links into link-aware frame embeddings, then model time.
        frame = tokens.mean(dim=1).reshape(b, w, -1)
        h = self.temporal(frame)
        pooled = h.mean(dim=1)
        y_hat = self.regressor(pooled)
        rec = self.reconstruct(h).reshape(b, w, 1, k, c).expand(-1, -1, l, -1, -1)
        return {"embedding": pooled, "prediction": y_hat, "reconstruction": rec}


def train_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer,
                device: str = "cuda" if torch.cuda.is_available() else "cpu") -> float:
    model.to(device).train()
    total = 0.0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        out = model(x)
        # Supports both supervised regression and self-reconstruction.
        if y.shape == x.shape:
            loss = torch.mean((out["reconstruction"] - x) ** 2)
        else:
            pred_loss = torch.nn.functional.smooth_l1_loss(out["prediction"], y)
            rec_loss = torch.mean((out["reconstruction"] - x) ** 2)
            loss = pred_loss + 0.05 * rec_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += float(loss.detach().cpu())
    return total / max(1, len(loader))


class ConformalAnomalyGate:
    """Distribution-free alert threshold from calibration scores."""
    def __init__(self, alpha: float = 0.01):
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        self.alpha = alpha
        self.threshold_: Optional[float] = None

    def fit(self, scores: np.ndarray) -> "ConformalAnomalyGate":
        scores = np.asarray(scores, dtype=float)
        if scores.ndim != 1 or len(scores) < 100:
            raise ValueError("provide at least 100 one-dimensional calibration scores")
        q = math.ceil((len(scores) + 1) * (1 - self.alpha)) / len(scores)
        self.threshold_ = float(np.quantile(scores, min(q, 1.0)))
        return self

    def predict(self, scores: np.ndarray) -> np.ndarray:
        if self.threshold_ is None:
            raise RuntimeError("fit the gate first")
        return np.asarray(scores) > self.threshold_
```

---

# Paper I — Multi-AP Wi‑Fi CSI Neural Sensing for Brake Pad Wear, Rotor/Drum Surface Anomalies, and Thermal Runaway Precursors

## Abstract

Brake defects remain a high-value target for vehicle safety research because degraded friction systems can produce longer stopping distances, asymmetric braking forces, wheel-end fires, and catastrophic loss of control. This paper proposes a low-cost, sensor-minimal architecture that uses Channel State Information from multiple Wi‑Fi access points mounted around a chassis to infer brake pad thickness, rotor or drum scoring, abnormal vibration modes, and thermal-runaway precursors. The approach is motivated by the availability of commodity CSI extraction on embedded Wi‑Fi devices and the observation that wheel-end components modulate RF multipath through vibration, thermal expansion, and geometry changes. We formulate a multi-link complex CSI signal model, propose synchronized access-point placement for passenger cars, motorcycles, heavy trucks, trailers, buses, and rail bogies, and design a neural inference stack combining phase calibration, contrastive pretraining, transformer sequence modeling, and conformal alert thresholds. The proposed system is not a replacement for certified brake inspection; rather, it is a scalable early-warning layer that flags deviations for driver awareness, fleet maintenance, and inspection prioritization.

**Keywords:** Wi‑Fi CSI, brake pad wear, heavy truck safety, anomaly detection, multi-access-point sensing, ESP32, rotor scoring, drum brakes, predictive maintenance.

## 1. Introduction

A truck, bus, train, motorcycle, or passenger vehicle is a dense electromechanical cavity. Wheels, rotors, drums, calipers, backing plates, brake chambers, suspension links, and chassis rails create a moving metallic environment that is difficult for ordinary wireless communication but potentially useful for sensing. A conventional brake health system normally relies on direct inspection, pressure sensors, wheel-speed sensors, thermal sensors, embedded wear wires, audible wear indicators, or driver symptoms. These mechanisms are useful, but they are not universal. Direct pad-thickness sensors add cost, harnessing, connector exposure, and failure modes. Visual inspection is periodic, not continuous. A sensorless RF approach would be valuable if it could detect early changes without placing one sensor on every friction surface.

This paper proposes **BrakeCSI**, a multi-access-point Wi‑Fi CSI monitoring system. Each access point or station records complex channel perturbations from links crossing the wheel-end region. The central gateway synchronizes packets, extracts link-level CSI, and feeds a neural model that estimates brake state. The target outputs are:

\[
\mathbf{y}_t=[d_{\mathrm{pad}}, r_{\mathrm{runout}}, q_{\mathrm{scoring}}, T_{\mathrm{proxy}}, A_{\mathrm{drag}}, A_{\mathrm{imbalance}}],
\]

where \(d_{\mathrm{pad}}\) is estimated remaining pad or lining thickness, \(r_{\mathrm{runout}}\) is a rotor/drum runout proxy, \(q_{\mathrm{scoring}}\) is a surface-damage score, \(T_{\mathrm{proxy}}\) is a thermal-deformation proxy, \(A_{\mathrm{drag}}\) is residual drag anomaly, and \(A_{\mathrm{imbalance}}\) is left-right or axle-to-axle imbalance.

The central claim is not that Wi‑Fi CSI can immediately replace calipers, thermocouples, or end-of-line brake dynos. The claim is that a cheap network of CSI-capable nodes can create an additional signal layer. It can observe subtle changes that occur under real road loading and can report when a specific wheel end drifts away from its own historical baseline.

## 2. Related Work and Motivation

Wi‑Fi CSI sensing is a mature research area for detecting motion, breathing, gestures, localization, and activity. CSI describes the amplitude and phase behavior of a wireless channel across OFDM subcarriers. Because multipath is affected by motion and material changes, CSI can become a non-contact sensor. Embedded devices such as ESP32-class boards have research tooling that can expose CSI streams to applications. However, vehicle brake monitoring is far more difficult than room-scale vital-sign monitoring. Brake components are metallic, hot, dirty, rotating, and partially shielded by wheels. The sensing problem must be treated as probabilistic anomaly detection under severe domain shift.

The safety motivation is significant. Large-truck crash research has repeatedly identified brake problems as a frequently coded associated factor. A monitoring system that catches a dragging brake, unusual pad wear, scored drum, failed slack adjustment, or hot wheel-end trend before a downhill grade or high-speed stop could reduce inspection burden and improve fleet triage.

## 3. Brake CSI Signal Model

Let a link \(\ell\) cross or graze a wheel-end region. The channel is decomposed into static chassis paths and brake-sensitive paths:

\[
H_{\ell,k}(t)=H_{\ell,k}^{\mathrm{static}}+H_{\ell,k}^{\mathrm{wheel}}(t)+H_{\ell,k}^{\mathrm{brake}}(t)+\eta_{\ell,k}(t).
\]

Brake-sensitive perturbations are driven by several mechanisms:

1. **Thickness and geometry shift:** As pad or lining thickness decreases, the effective position of caliper, backing plate, and friction interface changes slightly. The RF effect is small but may be amplified by multipath geometry.
2. **Rotor/drum surface damage:** Scoring, hot spots, deposits, cracks, and out-of-round drums introduce periodic vibration and acoustic-mechanical signatures coupled through the caliper bracket, knuckle, axle, and suspension.
3. **Thermal expansion:** Excessive brake heat changes geometry and material properties. Expansion modifies clearances, vibration modes, and possibly the CSI baseline.
4. **Dragging brakes:** A brake that does not release fully produces a distinct post-brake thermal and vibration tail.
5. **Imbalance:** Left-right deviations under comparable command and speed are often more robust than absolute estimates.

We model brake state as a latent vector \(\mathbf{s}^{(b)}_t\). The CSI feature vector \(\boldsymbol{\phi}_t\) is derived from amplitude, sanitized phase, subcarrier covariance, Doppler spectrum, and harmonic energy:

\[
\boldsymbol{\phi}_t=[\mu_A,\sigma_A,\mu_\varphi,\sigma_\varphi,\lambda_1(\mathbf{C}),\dots, E(f_w),E(2f_w),E(f_b),\kappa,\gamma],
\]

where \(f_w\) is wheel rotational frequency, \(f_b\) is a brake-event frequency band, \(\kappa\) is spectral kurtosis, and \(\gamma\) measures link coherence.

A supervised estimator for pad thickness can be written:

\[
\hat{d}_{i,t}=f_{\theta,i}(\boldsymbol{\phi}_{1:L,t-W:t},\mathbf{u}_{t-W:t}),
\]

where \(i\) indexes wheel end. The anomaly score for a wheel end is:

\[
A_{i,t}=\underbrace{|\hat{d}_{i,t}-\tilde{d}_{i,t}^{\mathrm{service}}|/\sigma_d}_{\text{thickness deviation}}+
\underbrace{D_{\mathrm{KL}}(P_{i,t}^{\mathrm{vib}}\|P_{i}^{\mathrm{baseline}})}_{\text{spectral drift}}+
\underbrace{\max(0,\Delta T_{i,t}^{\mathrm{proxy}}-\tau_T)}_{\text{thermal tail}}.
\]

Because direct thickness labels are sparse, the model uses hybrid learning:

\[
\mathcal{L}=\lambda_1\mathcal{L}_{\mathrm{reg}}(d,\hat{d})+
\lambda_2\mathcal{L}_{\mathrm{recon}}(\mathbf{X},\hat{\mathbf{X}})+
\lambda_3\mathcal{L}_{\mathrm{contrast}}+\lambda_4\mathcal{L}_{\mathrm{monotone}}.
\]

The monotonicity term penalizes impossible wear curves:

\[
\mathcal{L}_{\mathrm{monotone}}=\sum_t \max(0,\hat{d}_{t+1}-\hat{d}_{t}+\epsilon),
\]

for periods without pad replacement.

## 4. Hardware Architecture

### 4.1 Passenger Vehicles

A passenger vehicle can use six to eight CSI nodes:

- two near the front subframe,
- two near the rear subframe,
- one cabin gateway,
- one trunk or rear-body node,
- optional nodes near wheel wells.

Links should cross wheel-well volumes at oblique angles rather than trying to penetrate solid metal. The design goal is not direct imaging; it is repeatable change detection.

### 4.2 Heavy Trucks and Trailers

A tractor-trailer can use a hierarchical network. A tractor gateway collects CSI from nodes along frame rails, near steer axle, drive axles, fifth wheel, trailer frame, and rear bumper. Trailers can be detachable sub-networks identified by a cryptographic trailer ID. For an 18-wheel configuration, direct per-wheel coverage is not required if the model learns axle-group signatures and flags which cluster deviates.

### 4.3 Motorcycles

Motorcycles are attractive because the wheel/brake assemblies are exposed and the geometry is smaller. Two or three nodes can observe front and rear brake assemblies. However, lean angle, rider body position, and high vibration create strong confounders; inertial measurements should be used as conditioning variables.

### 4.4 Rail and Industrial Vehicles

Rail bogies, mining trucks, forklifts, and buses have repeatable routes and maintenance cycles, making them ideal for baseline learning. Rail braking systems may include disc brakes, tread brakes, and dynamic braking. CSI should be considered a supplementary wheel-end health channel rather than the primary brake assurance method.

## 5. Data Collection Protocol

A credible BrakeCSI dataset requires controlled labels:

1. **Static bench tests:** Vary pad thickness with shims or known pad sets. Record CSI across temperature and humidity.
2. **Dynamometer tests:** Apply controlled braking torque, speed, and temperature while introducing known rotor runout, pad taper, drum scoring, and drag.
3. **Road tests:** Record normal driving across surfaces, payloads, speeds, weather, and braking events.
4. **Maintenance labels:** At inspection, record pad thickness, rotor/drum condition, caliper slide health, slack adjuster status, chamber stroke, and thermal evidence.
5. **Fault injection:** Use safe, controlled lab faults only. Do not intentionally drive unsafe brakes on public roads.

A minimal label schema is:

\[
\mathcal{D}=\{(\mathbf{X}^{(n)}_{t-W:t},\mathbf{u}^{(n)}_{t-W:t},\mathbf{g}^{(n)},\mathbf{y}^{(n)}_t, m^{(n)}_t)\}_{n=1}^N,
\]

where \(m_t\) is a mask indicating which labels are available.

## 6. Neural Architecture

BrakeCSI uses a three-stage architecture:

1. **CSI calibration block:** phase unwrapping, CFO/SFO compensation, link-pair conjugate products, robust standardization.
2. **Representation model:** cross-link transformer or temporal convolutional network trained with masked reconstruction and contrastive augmentation.
3. **Task heads:** pad-thickness regression, rotor/drum damage classification, drag/heat anomaly scoring, and uncertainty estimation.

The prediction distribution is:

\[
p(\mathbf{y}_t|\mathbf{X}_{t-W:t},\mathbf{u}_{t-W:t})=\mathcal{N}(\boldsymbol{\mu}_\theta,\mathrm{diag}(\boldsymbol{\sigma}_\theta^2)).
\]

The negative log-likelihood loss is:

\[
\mathcal{L}_{\mathrm{NLL}}=\frac{1}{2}\sum_j\left[\frac{(y_j-\mu_j)^2}{\sigma_j^2}+\log\sigma_j^2\right].
\]

A high uncertainty output should degrade to “inspect soon,” not a precise false claim.

## 7. Brake-Specific Python: Event Segmentation and Drag Detection

```python
import numpy as np
from scipy.signal import welch


def segment_brake_events(speed, brake_pressure, timestamps, min_pressure=0.1):
    """Return start/end indices for brake events based on pressure or command.

    This assumes brake_pressure is normalized [0, 1]. For air brakes, replace
    with chamber pressure, pedal command, or inferred deceleration.
    """
    active = np.asarray(brake_pressure) > min_pressure
    edges = np.diff(active.astype(int), prepend=0, append=0)
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0]
    events = []
    for s, e in zip(starts, ends):
        if e - s > 10 and np.nanmax(speed[s:e]) > 2.0:
            events.append((int(s), int(e)))
    return events


def wheel_harmonic_energy(csi_amp, sample_hz, wheel_rpm, harmonics=(1, 2, 3), band_hz=0.4):
    """Estimate CSI spectral energy at wheel rotation harmonics.

    csi_amp: [T, links, subcarriers] amplitude or filtered amplitude.
    Returns harmonic energy per link.
    """
    x = np.nanmean(csi_amp, axis=2)  # [T, L]
    f, pxx = welch(x, fs=sample_hz, nperseg=min(512, len(x)), axis=0)
    f0 = np.nanmedian(wheel_rpm) / 60.0
    energies = []
    for h in harmonics:
        mask = np.abs(f - h * f0) <= band_hz
        energies.append(np.trapz(pxx[mask], f[mask], axis=0) if np.any(mask) else np.zeros(x.shape[1]))
    return np.stack(energies, axis=0)  # [H, L]


def post_brake_drag_score(csi_amp, brake_event, sample_hz, wheel_rpm,
                          pre_s=3.0, post_s=8.0):
    """Compare post-release harmonic energy with pre-brake baseline.

    A dragging brake may continue to heat/vibrate after release. This returns a
    robust ratio, not a diagnosis.
    """
    s, e = brake_event
    pre_n, post_n = int(pre_s * sample_hz), int(post_s * sample_hz)
    pre = csi_amp[max(0, s - pre_n):s]
    post = csi_amp[e:min(len(csi_amp), e + post_n)]
    if len(pre) < sample_hz or len(post) < sample_hz:
        return np.nan
    e_pre = wheel_harmonic_energy(pre, sample_hz, wheel_rpm[max(0, s - pre_n):s]).sum()
    e_post = wheel_harmonic_energy(post, sample_hz, wheel_rpm[e:min(len(csi_amp), e + post_n)]).sum()
    return float(np.log1p(e_post) - np.log1p(e_pre))
```

## 8. Validation Metrics

For pad thickness regression:

\[
\mathrm{MAE}=\frac{1}{N}\sum_i|d_i-\hat{d}_i|,
\quad
\mathrm{PICP}=\frac{1}{N}\sum_i\mathbb{1}[d_i\in[\ell_i,u_i]].
\]

For anomaly detection:

\[
\mathrm{FPR}=\frac{FP}{FP+TN},\quad
\mathrm{TPR}=\frac{TP}{TP+FN},\quad
\mathrm{MTTD}=\mathbb{E}[t_{\mathrm{alert}}-t_{\mathrm{fault\ onset}}].
\]

The most important fleet metric is not a single laboratory accuracy number. It is the rate of actionable alerts that lead to confirmed inspection findings per vehicle-mile:

\[
\mathrm{Yield}=\frac{\#\ \mathrm{confirmed\ brake\ findings}}{\#\ \mathrm{alerts}},\quad
\mathrm{Burden}=\frac{\#\ \mathrm{alerts}}{10^6\ \mathrm{vehicle\ miles}}.
\]

## 9. Limitations

BrakeCSI faces severe limitations:

- metallic shielding and multipath complexity;
- changing payload and suspension geometry;
- rain, mud, ice, brake dust, and wheel-well contamination;
- node placement sensitivity;
- domain shift across vehicle models and brake types;
- difficulty obtaining rare dangerous-fault labels;
- risk of false reassurance if the system is marketed beyond validation.

The correct deployment posture is conservative: “possible anomaly; inspect wheel end,” not “brake is safe.”

## 10. Conclusion

Multi-AP CSI brake monitoring is a plausible research direction because brake degradation changes vibration, heat, geometry, and multipath. Its strongest early application is not exact pad metrology on every wheel; it is relative anomaly detection across repeated operating regimes. A low-cost ESP32-class prototype could collect meaningful datasets quickly, but the path from prototype to road safety system requires controlled experiments, fleet validation, cybersecurity controls, and rigorous functional-safety engineering.

---

# Paper II — Wi‑Fi CSI and Deep Sequential Models for Hidden Tire Defects: Underinflation, Internal Bubbles, Belt Separation, and Retread Failure Precursors

## Abstract

Tire failures can be sudden, violent, and hazardous to surrounding road users, especially for motorcycles and passenger vehicles near heavy trucks. Some dangerous tire conditions are not visible during casual inspection: underinflation may be hard to see, belt separation can begin internally, and sidewall bubbles may be partially hidden or intermittent under load. This paper proposes **TireCSI**, a multi-link Wi‑Fi CSI monitoring framework that uses embedded access points around a vehicle chassis to detect abnormal tire deformation, rotational vibration harmonics, hidden bubbles, retread separation precursors, and pressure-loss signatures. The system complements, rather than replaces, tire pressure monitoring systems (TPMS). TireCSI is formulated as a weakly supervised anomaly detection problem using wheel-speed conditioning, spectral sidebands, axle-pair comparisons, and learned embeddings. We present a signal model, validation protocol, and Python code for rotational synchronization and defect scoring.

**Keywords:** tire anomaly detection, Wi‑Fi CSI, underinflation, belt separation, retread, TPMS, motorcycle safety, heavy trucks, sequence models.

## 1. Introduction

A tire is a rotating pressure vessel, spring, damper, heat generator, and contact patch. Its state affects braking distance, lateral stability, fuel economy, ride, and debris risk. Tire pressure monitoring systems are valuable, but they normally focus on pressure thresholds, not every internal structural defect. Visual inspection may miss underinflation in radial tires and cannot reliably identify early belt separation or hidden internal damage. For heavy trucks, a failed retread or casing can become road debris that threatens other vehicles.

TireCSI proposes that Wi‑Fi CSI links near the wheel wells and frame can observe tire-state changes indirectly. A tire with low pressure deforms differently at the contact patch, changes wheel-end vibration, heats differently, and modulates multipath in a periodic way tied to wheel rotation. A tire with a bubble, belt separation, or retread delamination can introduce nonuniform radial stiffness and rotating imbalance. These effects may create CSI sidebands synchronized with wheel rotation.

The target outputs are:

\[
\mathbf{y}_t=[\Delta P, A_{\mathrm{bubble}}, A_{\mathrm{belt}}, A_{\mathrm{retread}}, A_{\mathrm{imbalance}}, A_{\mathrm{thermal}}].
\]

Here \(\Delta P\) is a pressure-loss proxy relative to baseline, and the remaining terms are anomaly scores rather than direct certified measurements.

## 2. Tire Failure Phenomenology

A tire anomaly can affect CSI through several physical pathways:

1. **Radial deformation:** Underinflation increases sidewall flex and contact patch length.
2. **Rotating nonuniformity:** Bubbles, flat spots, broken belts, and separations create periodic disturbances at \(f_w\) and harmonics.
3. **Heat buildup:** Underinflation and separation can increase internal heat, altering material behavior and wheel-well convection.
4. **Debris precursor motion:** Retread edges may flap or vibrate before separation.
5. **Axle imbalance:** A tire on one side or one position deviates from paired tires under similar load.

Let \(\delta r(\theta,t)\) be radial deformation as a function of wheel angle \(\theta\). A simplified tire defect representation is:

\[
\delta r(\theta,t)=\delta_0(P,L,v)+\sum_{m=1}^M a_m(t)\cos(m\theta+\psi_m(t))+\epsilon(\theta,t),
\]

where \(P\) is pressure, \(L\) is load, \(v\) is speed, and \(a_m\) captures nonuniformities. CSI features should show energy near:

\[
f_m=m\frac{\omega_w}{2\pi},\quad m=1,2,3,\dots
\]

with sidebands from suspension resonance and road texture.

## 3. TireCSI Signal Model

The CSI observation can be written:

\[
\mathbf{X}_t=\mathcal{F}(P_t,L_t,v_t,\delta r_t,\mathbf{road}_t,\mathbf{g})+\boldsymbol{\eta}_t.
\]

Because \(\mathbf{road}_t\) is a strong confounder, the model must compare tire signatures under matched operating conditions. Define a condition vector:

\[
\mathbf{c}_t=[v_t, a_t, \omega_{w,t}, L_t, T_{amb,t}, \rho_{road,t}],
\]

where \(\rho_{road,t}\) is a learned road-roughness embedding. The anomaly score for tire \(i\) is based on residuals after conditioning:

\[
A_{i,t}=\left\|\boldsymbol{\phi}_{i,t}-\mathbb{E}[\boldsymbol{\phi}_{i,t}|\mathbf{c}_t,\mathrm{healthy}]
\right\|_{\Sigma^{-1}(\mathbf{c}_t)}^2.
\]

Axle-pair contrast improves robustness:

\[
C_{i,j,t}=\|\mathbf{z}_{i,t}-\mathbf{z}_{j,t}\|_2,
\]

where \(i\) and \(j\) are paired left-right tires on the same axle. For dual tires, the comparison can include inner/outer position estimates if geometry supports it.

## 4. Hidden Bubble and Belt-Separation Detection

A hidden bubble acts like a localized stiffness change. As it rotates under load, it creates an impulse-like disturbance. In the frequency domain, that appears as harmonic broadening and transient peaks. A belt-separation precursor may create growth in one or more rotating harmonics over time:

\[
G_m(t)=\frac{E_t(mf_w\pm\Delta f)}{E_{\mathrm{baseline}}(mf_w\pm\Delta f)+\epsilon}.
\]

The growth rate is:

\[
\dot{G}_m(t)=\frac{G_m(t)-G_m(t-\Delta T)}{\Delta T}.
\]

A conservative alert triggers when the growth rate and cross-link consistency exceed thresholds:

\[
\mathrm{alert}_{i,t}=\mathbb{1}\left[\max_m G_{m,i}(t)>\tau_G\right]\cdot
\mathbb{1}\left[\Gamma_{i,t}>\tau_\Gamma\right],
\]

where \(\Gamma_{i,t}\) is a coherence score across links near tire \(i\).

## 5. Retread Failure Precursors

Retread separation may involve edge lifting, heat, casing fatigue, underinflation, overload, road hazard damage, or manufacturing/maintenance variables. TireCSI cannot determine root cause from RF alone. It can, however, learn a pre-separation pattern if fleets collect enough maintenance labels. A retread precursor model should use survival analysis:

\[
h_i(t|\mathbf{z}_t)=h_0(t)\exp(\boldsymbol{\beta}^{\top}\mathbf{z}_{i,t}),
\]

where \(h_i\) is the hazard of inspection-confirmed separation or removal for tire \(i\), and \(\mathbf{z}_{i,t}\) is a CSI-derived embedding. The output should be a risk band, not a deterministic prediction.

## 6. Prototype Node Placement

For a tractor-trailer:

- tractor steer axle: two frame-rail nodes plus gateway;
- drive axles: four to six nodes along frame rails and suspension crossmembers;
- trailer axles: four to eight low-cost nodes powered from trailer electrical lines;
- optional smartphone or rugged tablet gateway for display and data upload.

For motorcycles:

- one node near the front fork or fairing,
- one near rear subframe/swingarm,
- phone gateway on rider or bike.

For passenger vehicles:

- two front nodes, two rear nodes, one cabin gateway.

The system should detect node failure explicitly. A CSI node that goes silent is a network fault, not a missing tire anomaly.

## 7. Tire-Specific Python: Rotational Order Tracking

```python
import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import stft


def resample_by_wheel_angle(signal, timestamps, wheel_rpm, samples_per_rev=128):
    """Order-track a signal by cumulative wheel angle.

    signal: [T] or [T, features]
    timestamps: seconds
    wheel_rpm: [T]
    Returns signal sampled uniformly in wheel angle, which makes tire-fixed
    defects easier to see across changing vehicle speed.
    """
    timestamps = np.asarray(timestamps, dtype=float)
    wheel_hz = np.asarray(wheel_rpm, dtype=float) / 60.0
    dt = np.diff(timestamps, prepend=timestamps[0])
    theta = np.cumsum(2 * np.pi * wheel_hz * dt)
    theta_grid = np.arange(theta[0], theta[-1], 2 * np.pi / samples_per_rev)
    if len(theta_grid) < samples_per_rev:
        raise ValueError("not enough rotation for order tracking")
    f = interp1d(theta, signal, axis=0, bounds_error=False, fill_value="extrapolate")
    return theta_grid, f(theta_grid)


def tire_order_features(csi_amp_link, timestamps, wheel_rpm, samples_per_rev=128, max_order=12):
    """Compute wheel-order spectral features from one CSI link.

    csi_amp_link: [T, subcarriers] amplitude for a tire-sensitive link.
    """
    signal = np.nanmean(csi_amp_link, axis=1)
    theta, s = resample_by_wheel_angle(signal, timestamps, wheel_rpm, samples_per_rev)
    n_revs = len(s) // samples_per_rev
    s = s[:n_revs * samples_per_rev].reshape(n_revs, samples_per_rev)
    spectrum = np.abs(np.fft.rfft(s - s.mean(axis=1, keepdims=True), axis=1))
    orders = np.arange(spectrum.shape[1])
    feats = {f"order_{o}": float(np.median(spectrum[:, o])) for o in range(1, min(max_order, len(orders) - 1) + 1)}
    feats["order_kurtosis"] = float(np.mean(((spectrum - spectrum.mean()) / (spectrum.std() + 1e-6)) ** 4))
    return feats


class TireRiskSmoother:
    """Temporal smoothing with hysteresis to reduce nuisance alerts."""
    def __init__(self, rise=0.25, fall=0.03, high=0.85, low=0.55):
        self.score = 0.0
        self.rise = rise
        self.fall = fall
        self.high = high
        self.low = low
        self.active = False

    def update(self, raw_probability: float) -> bool:
        target = np.clip(raw_probability, 0.0, 1.0)
        alpha = self.rise if target > self.score else self.fall
        self.score = (1 - alpha) * self.score + alpha * target
        if not self.active and self.score >= self.high:
            self.active = True
        elif self.active and self.score <= self.low:
            self.active = False
        return self.active
```

## 8. Experimental Design

### 8.1 Bench and Drum Testing

- Vary pressure from normal to controlled underinflation.
- Use tire dynamometer or safe roller rig.
- Introduce certified test articles with known bubbles, belt separations, flat spots, and retread damage where legally and safely possible.
- Capture synchronized TPMS, thermal camera, accelerometer, wheel speed, and CSI.

### 8.2 Fleet Study

Collect longitudinal CSI from fleet tires over service life. At each maintenance event, record:

- tire position,
- casing age,
- retread status,
- pressure logs,
- tread depth,
- visible damage,
- reason for removal,
- whether separation was confirmed.

The self-supervised pretraining objective is:

\[
\mathcal{L}_{\mathrm{CPC}}=-\mathbb{E}\left[\log\frac{\exp(\mathbf{z}_{t+h}^{\top}\mathbf{W}_h\mathbf{z}_t)}{\sum_{j}\exp(\mathbf{z}_{j}^{\top}\mathbf{W}_h\mathbf{z}_t)}\right],
\]

which trains embeddings to predict future healthy dynamics. Deviations become detectable residuals.

## 9. Relationship to TPMS

TireCSI should not be marketed as a replacement for TPMS. TPMS directly measures or infers pressure and has regulatory significance. TireCSI can complement TPMS by detecting structural anomalies, pressure-loss dynamics before threshold alerts, unusual wheel-order vibration, and node-level network faults. A practical alert stack might be:

- **Level 0:** no issue; data quality normal.
- **Level 1:** weak deviation; recheck after stable driving.
- **Level 2:** persistent tire-position anomaly; inspect at next safe stop.
- **Level 3:** rapid growth or cross-link coherence; reduce speed and inspect immediately when safe.

## 10. Limitations

- Road roughness can dominate tire signatures.
- Tire brands, sizes, loads, and axle positions vary widely.
- Hidden defects are rare and hard to label.
- Wi‑Fi node placement may not isolate inner dual tires.
- Temperature, rain, snow, mud, and metallic trailer structures can degrade the channel.
- False positives can burden drivers; false negatives can be dangerous.

## 11. Conclusion

TireCSI is best viewed as a low-cost screening layer that turns a vehicle’s RF network into an anomaly monitor. Its most promising early use is longitudinal and comparative: the same tire, axle, or vehicle observed over time, compared against matched operating conditions and paired wheel positions. A rigorous validation program could determine whether hidden tire anomalies create repeatable CSI signatures before visible failure.

---

# Paper III — RF-Visible Electrical Harness Anomaly Detection in Vehicles Using CSI, Network Self-Diagnostics, and Multimodal Neural Residuals

## Abstract

Electrical faults are a recurring source of vehicle reliability and fire risk. Wiring harnesses can suffer abrasion, corrosion, water ingress, connector fretting, intermittent shorts, high-resistance joints, and thermal damage. Direct electrical diagnostics are essential, but many faults are intermittent and spatially distributed. This paper proposes **WireCSI**, an auxiliary anomaly detection layer using Wi‑Fi CSI links, embedded node self-diagnostics, and multimodal learning to identify RF-visible harness changes and network symptoms associated with electrical degradation. Unlike brake and tire monitoring, wiring anomaly detection cannot rely on CSI alone. Instead, WireCSI fuses CSI perturbations, packet loss, RSSI, node voltage, temperature, CAN/OBD fault context where available, and electrical-load state. The system is designed to detect abnormal patterns and route vehicles to inspection before faults escalate.

**Keywords:** vehicle wiring, electrical fire prevention, Wi‑Fi CSI, anomaly detection, intermittent faults, harness diagnostics, predictive maintenance.

## 1. Introduction

A modern vehicle contains extensive wiring: power distribution, lighting, sensors, actuators, communication buses, battery systems, charging hardware, infotainment, trailer connectors, and auxiliary equipment. Heavy trucks and motorcycles add harsh vibration, weather exposure, maintenance modifications, and long service lives. Electrical faults can be difficult because they may appear only when the harness moves, heats, gets wet, or carries a particular load.

WireCSI extends the multi-node Wi‑Fi network into an electrical anomaly observer. The Wi‑Fi nodes do not “see electricity” directly in the same way a voltmeter does. Instead, they can observe:

- RF channel changes from harness movement, connector displacement, thermal deformation, moisture, and dielectric changes;
- network-level symptoms such as packet loss, link instability, or node resets;
- local node power symptoms such as brownouts, ripple, or voltage sag;
- correlated changes under electrical load states.

The output is an inspection-oriented risk estimate:

\[
\mathbf{y}_t=[A_{\mathrm{harness}},A_{\mathrm{connector}},A_{\mathrm{moisture}},A_{\mathrm{brownout}},A_{\mathrm{thermal}},A_{\mathrm{arc\ proxy}}].
\]

The phrase “arc proxy” is deliberate: an ESP32 Wi‑Fi CSI system should not claim certified arc-fault detection without specialized hardware and validation.

## 2. Electrical Fault Mechanisms

Common harness fault mechanisms include:

1. **Abrasion and chafing:** insulation wears against metal brackets or edges.
2. **Connector fretting:** vibration causes micro-motion and intermittent resistance.
3. **Water ingress:** moisture changes leakage paths and connector behavior.
4. **High-resistance joint:** heating occurs under load.
5. **Intermittent short:** fault appears only at certain vibration/temperature states.
6. **Aftermarket wiring faults:** poor routing, undersized wire, missing fuses, or loose grounds.
7. **Trailer-connector faults:** exposed plugs, corrosion, and repeated coupling cycles.

A useful monitoring system must correlate anomalies with load state. Let \(\mathbf{l}_t\) be an electrical-load vector: headlights, brake lights, fans, pumps, trailer lighting, ABS pump, compressor, battery charging, and auxiliary equipment.

\[
A_t=f_\theta(\mathbf{X}_{t-W:t}^{\mathrm{CSI}},\mathbf{r}_{t-W:t}^{\mathrm{net}},\mathbf{v}_{t-W:t}^{\mathrm{node}},\mathbf{l}_{t-W:t}).
\]

Here \(\mathbf{r}^{\mathrm{net}}\) includes packet error rate, retransmissions, RSSI, CSI confidence, and missing-node events; \(\mathbf{v}^{\mathrm{node}}\) includes node supply voltage, temperature, reset count, and brownout flags.

## 3. Multimodal Residual Model

A healthy vehicle has predictable relationships among load, voltage, temperature, and network quality. The model learns the expected observation:

\[
\hat{\mathbf{o}}_t=g_\theta(\mathbf{l}_{t-W:t},\mathbf{a}_{t-W:t},T_{amb},\mathrm{vehicle\ mode}),
\]

where \(\mathbf{o}_t=[\mathbf{X}_t,\mathbf{r}_t,\mathbf{v}_t]\). The residual is:

\[
\mathbf{e}_t=\mathbf{o}_t-\hat{\mathbf{o}}_t.
\]

For intermittent faults, the temporal pattern matters more than an instantaneous threshold. We define burstiness:

\[
B_t=\frac{\mathrm{Var}(e_{t-W:t})}{\mathbb{E}[|e_{t-W:t}|]+\epsilon}.
\]

A high-resistance connection may produce a load-dependent temperature residual:

\[
R_{\mathrm{thermal}}(t)=T_{node}(t)-\mathbb{E}[T_{node}|I_{load},T_{amb},v,\mathrm{sun},\mathrm{engine\ state}].
\]

A moisture event may produce a gradual link change after rain or wash:

\[
M_t=\sigma\left(\mathbf{w}^{\top}[\Delta \mathrm{RSSI},\Delta \mathrm{CSI\ covariance},\mathrm{humidity\ proxy},\mathrm{time\ since\ rain}]+b\right).
\]

## 4. CSI Use Cases for Wiring

### 4.1 Harness Motion and Bracket Failures

A harness that comes loose can move differently under vibration. CSI links crossing the engine bay, underbody, trailer connector region, or motorcycle frame may detect a new vibration mode. This is similar to structural vibration monitoring.

### 4.2 Connector Heating and Thermal Expansion

A high-resistance connection can heat under load. Heat may change local geometry and node temperature, but Wi‑Fi CSI should be a secondary cue. A better design includes low-cost node temperature and supply-voltage telemetry.

### 4.3 Water Ingress

Moisture has RF effects and also changes electrical leakage paths. The model can detect after-rain deviations but must distinguish them from normal wet-road multipath.

### 4.4 Network Self-Diagnostics

One advantage of a distributed Wi‑Fi system is that its own health is observable. If a node loses power, browns out, reboots, or drops links, the gateway can report a network fault. This is not the same as diagnosing vehicle wiring, but it prevents silent sensor failure.

## 5. Python: Multimodal Harness Anomaly Model

```python
import torch
from torch import nn


class GatedResidualFusion(nn.Module):
    """Fuse CSI embedding, network telemetry, and electrical load state.

    Inputs:
      csi_z: [B, T, D1] learned CSI embedding
      net_x: [B, T, D2] packet loss, RSSI, reset flags, node voltage, temp
      load_x:[B, T, D3] electrical loads and vehicle state
    Output:
      anomaly logits for harness/connector/moisture/brownout/thermal proxies
    """
    def __init__(self, d_csi: int, d_net: int, d_load: int, hidden: int = 256, heads: int = 8):
        super().__init__()
        self.csi_proj = nn.Linear(d_csi, hidden)
        self.net_proj = nn.Linear(d_net, hidden)
        self.load_proj = nn.Linear(d_load, hidden)
        self.gate = nn.Sequential(
            nn.Linear(3 * hidden, hidden), nn.GELU(), nn.Linear(hidden, 3), nn.Softmax(dim=-1)
        )
        layer = nn.TransformerEncoderLayer(hidden, heads, 4 * hidden, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=3)
        self.predict_obs = nn.Linear(hidden, d_net)  # reconstruct expected telemetry
        self.classifier = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 6))

    def forward(self, csi_z, net_x, load_x):
        a = self.csi_proj(csi_z)
        b = self.net_proj(net_x)
        c = self.load_proj(load_x)
        weights = self.gate(torch.cat([a, b, c], dim=-1)).unsqueeze(-1)
        fused = weights[..., 0, :] * a + weights[..., 1, :] * b + weights[..., 2, :] * c
        h = self.encoder(fused)
        pooled = h.mean(dim=1)
        return {"logits": self.classifier(pooled), "net_reconstruction": self.predict_obs(h), "gates": weights.squeeze(-1)}


def harness_loss(outputs, labels, net_x, class_weight=None):
    """Semi-supervised loss: classification when labels exist plus telemetry prediction."""
    logits = outputs["logits"]
    mask = ~torch.isnan(labels).any(dim=1)
    if mask.any():
        cls = torch.nn.functional.binary_cross_entropy_with_logits(
            logits[mask], labels[mask], pos_weight=class_weight
        )
    else:
        cls = torch.tensor(0.0, device=logits.device)
    rec = torch.nn.functional.smooth_l1_loss(outputs["net_reconstruction"], net_x)
    return cls + 0.1 * rec
```

## 6. Inspection Workflow

WireCSI alerts should be mapped to practical inspection tasks:

- **Harness motion alert:** inspect clips, routing, abrasion points, underbody harness, trailer pigtail.
- **Moisture alert:** inspect connector seals, drain paths, corrosion, water intrusion.
- **Thermal/load alert:** inspect fuses, grounds, high-current connectors, alternator/battery leads, pump/fan circuits.
- **Brownout/network alert:** inspect node power supply first, then related vehicle power circuit.

The system must provide confidence and evidence:

\[
\mathrm{Evidence}_t=\{\mathrm{top\ links},\mathrm{load\ state},\mathrm{time\ pattern},\mathrm{node\ health},\mathrm{comparison\ vehicles}\}.
\]

A technician should see what changed and under what conditions.

## 7. Experimental Design

A responsible WireCSI study can use non-destructive fault simulation:

- vibration table with harness segments and connectors;
- variable resistance loads to simulate heating safely;
- environmental chamber for humidity and temperature;
- controlled connector looseness and corrosion coupons;
- vehicle road tests with safe, fused test circuits;
- no unsafe intentional shorts on public roads.

Labels should include measured resistance, thermal camera data, connector condition, moisture exposure, and fault presence.

## 8. Cybersecurity and Failure Modes

Because the system uses wireless nodes, cybersecurity is central. Threats include spoofed CSI packets, rogue nodes, denial of service, data poisoning, and malicious firmware. Mitigations:

\[
\mathrm{Trust}=\mathrm{Auth}(\mathrm{node})\land\mathrm{Fresh}(\mathrm{packet})\land\mathrm{Valid}(\mathrm{firmware})\land\mathrm{Consistent}(\mathrm{physics}).
\]

Practical controls include device certificates, signed firmware, secure boot where available, encrypted telemetry, replay counters, gateway-side anomaly checks, and separation from vehicle control networks.

## 9. Limitations

WireCSI has weaker direct observability than brake/tire vibration monitoring. Electrical faults may not create a CSI signature. CSI can help detect physical harness movement, moisture, and correlated network instability, but certified electrical protection still requires fuses, circuit breakers, insulation design, arc-fault hardware where appropriate, and proper maintenance.

## 10. Conclusion

WireCSI should be framed as a multimodal diagnostic assistant. Its best contribution is not “Wi‑Fi sees every wire fault,” but “a distributed RF and telemetry network detects abnormal harness-adjacent behavior, validates its own node health, and directs inspection before problems become fire hazards.”

---

# Paper IV — Fuel-Line and Exhaust-System Fire-Prevention Monitoring Using Wi‑Fi CSI, Thermal-Mechanical Signatures, and Fleet-Scale Anomaly Learning

## Abstract

Fuel-line leaks, evaporative-system faults, exhaust heat-shield failures, cracked exhaust components, and abnormal thermal conditions can contribute to vehicle fire risk. Direct gas, pressure, temperature, and inspection methods remain essential, but a distributed Wi‑Fi CSI network may provide an inexpensive early-warning layer by observing vibration changes, dielectric changes from fluid presence, heat-induced deformation, shield looseness, and abnormal thermal-mechanical coupling. This paper proposes **FireCSI**, an alert-only monitoring system for fuel-line and exhaust-related fire-prevention anomalies. FireCSI fuses CSI, node temperature, vehicle operating state, exhaust-load context, and maintenance labels. It uses a physics-informed anomaly score, neural sequence models, and conservative escalation logic. The system is intended to recommend inspection, not to certify the absence of leaks or command fuel/exhaust interventions.

**Keywords:** vehicle fire prevention, fuel line anomaly, exhaust anomaly, Wi‑Fi CSI, thermal-mechanical sensing, predictive maintenance, fleet safety.

## 1. Introduction

Vehicle fire prevention is a layered problem. Good design, proper routing, shielding, materials, fusing, pressure integrity, thermal management, maintenance, and recalls are all part of the safety stack. A low-cost sensing system can help only if it respects these layers. FireCSI proposes to use multi-node Wi‑Fi CSI and local telemetry as an additional early-warning signal for:

- fuel-line vibration, looseness, or routing anomalies;
- possible liquid presence near normally dry regions;
- exhaust heat-shield looseness or missing shield behavior;
- abnormal exhaust vibration signatures;
- post-shutdown heat soak deviations;
- thermal-mechanical patterns that differ from baseline.

The system cannot smell fuel, chemically identify gasoline, diesel, or vapor, or prove that a hot surface is safe. It can flag unusual patterns that merit inspection.

## 2. Fire-Relevant Physical Mechanisms

### 2.1 Fuel-Line Anomalies

Fuel systems include tanks, pumps, filters, rails, injectors, hoses, hard lines, vapor lines, seals, and connectors. Potential precursors include loosened clips, rubbing lines, cracked connectors, injector seepage, pressure pulsation changes, and liquid accumulation. A Wi‑Fi CSI system may detect line motion, clip failure, or local dielectric changes if a link traverses the affected region.

### 2.2 Exhaust-System Anomalies

Exhaust components are hot, vibrating, and exposed. Cracked pipes, loose brackets, missing heat shields, failed flex sections, or contact with debris can create abnormal vibration and thermal signatures. Heat shields are particularly CSI-visible because they are metallic surfaces that can rattle, shift, or detach.

### 2.3 Thermal-Mechanical Coupling

A healthy vehicle has repeatable warm-up and cool-down behavior. Let \(T_{proxy}(t)\) be a node temperature or CSI-derived thermal deformation proxy. Under similar engine load and ambient conditions, deviations may indicate shield loss, restricted exhaust, abnormal rubbing, or nearby fluid/contact changes:

\[
T_{proxy}(t)=h_\theta(P_{engine,t},v_t,T_{amb},\mathrm{drive\ cycle})+e_t.
\]

A persistent positive residual:

\[
R_T(t)=T_{proxy}(t)-\hat{T}_{proxy}(t)>\tau_T
\]

should trigger inspection when supported by spatial and temporal evidence.

## 3. FireCSI Signal Model

FireCSI models each risk zone \(z\): engine bay, fuel rail, underbody fuel lines, tank region, catalytic converter, exhaust tunnel, muffler, trailer auxiliary heater, battery-adjacent wiring, and motorcycle exhaust/fuel routing.

The zone embedding is:

\[
\mathbf{z}_{z,t}=\mathrm{Pool}_{\ell\in\mathcal{L}(z)}\left(\mathrm{Encoder}(\mathbf{X}_{\ell,t-W:t})\right).
\]

The risk score is:

\[
A_{z,t}=\lambda_1D_M(\mathbf{z}_{z,t},\boldsymbol{\mu}_{z,c})+
\lambda_2|R_{T,z,t}|+
\lambda_3V_{z,t}^{\mathrm{rattle}}+
\lambda_4L_{z,t}^{\mathrm{liquid\ proxy}}+
\lambda_5N_{z,t}^{\mathrm{node\ health}}.
\]

Here \(D_M\) is Mahalanobis distance in a condition cluster, \(V^{\mathrm{rattle}}\) is high-frequency metal vibration energy, \(L^{\mathrm{liquid\ proxy}}\) is a dielectric-change feature, and \(N^{\mathrm{node\ health}}\) covers power/network anomalies.

## 4. Fuel-Line Dielectric Proxy

A liquid near an RF path can change attenuation and phase. The effect depends on composition, volume, geometry, frequency, and surrounding metal. FireCSI should treat this as a weak cue:

\[
L_{z,t}=\left\|\mathbf{C}_{z,t}^{\mathrm{amp}}-\mathbf{C}_{z,\mathrm{dry}}^{\mathrm{amp}}\right\|_F+
\beta\left\|\mathbf{C}_{z,t}^{\mathrm{phase}}-\mathbf{C}_{z,\mathrm{dry}}^{\mathrm{phase}}\right\|_F.
\]

This cannot identify the liquid. It can say that a normally stable zone changed in a way consistent with contamination, water, mud, fuel, oil, or geometry change.

## 5. Exhaust Rattle and Shield Detection

A loose heat shield can create narrow-band or broadband rattling. The short-time spectral energy is:

\[
S_z(f,t)=\left|\sum_{n=0}^{N-1}x_z[n]w[n-t]e^{-j2\pi fn/N}\right|^2.
\]

A rattle index is:

\[
V_{z,t}^{\mathrm{rattle}}=\frac{\int_{f_a}^{f_b}S_z(f,t)df}{\int_{0}^{f_N}S_z(f,t)df+\epsilon},
\]

where \([f_a,f_b]\) is a high-frequency band selected during calibration. The model compares this ratio under matched RPM, speed, and load.

## 6. FireCSI Python: Zone Risk Engine

```python
from dataclasses import dataclass
from typing import Mapping, Sequence
import numpy as np


@dataclass
class ZoneEvidence:
    zone: str
    anomaly_score: float
    thermal_residual: float
    rattle_index: float
    liquid_proxy: float
    node_health_score: float
    top_links: Sequence[str]
    recommended_action: str


class ZoneRiskEngine:
    """Condition-cluster Mahalanobis risk scoring for fire-prevention zones."""
    def __init__(self, baselines: Mapping[str, Mapping[str, np.ndarray]], weights=None):
        self.baselines = baselines
        self.weights = weights or {
            "mahal": 1.0, "thermal": 0.8, "rattle": 0.7, "liquid": 0.7, "node": 0.5
        }

    @staticmethod
    def mahalanobis(x, mean, cov_inv):
        d = x - mean
        return float(np.sqrt(np.maximum(d @ cov_inv @ d.T, 0.0)))

    def score_zone(self, zone, condition, embedding, thermal_residual,
                   rattle_index, liquid_proxy, node_health, top_links):
        key = f"{zone}:{condition}"
        base = self.baselines.get(key) or self.baselines.get(f"{zone}:default")
        if base is None:
            raise KeyError(f"missing baseline for {zone}")
        m = self.mahalanobis(np.asarray(embedding), base["mean"], base["cov_inv"])
        score = (
            self.weights["mahal"] * m +
            self.weights["thermal"] * max(0.0, thermal_residual) +
            self.weights["rattle"] * rattle_index +
            self.weights["liquid"] * liquid_proxy +
            self.weights["node"] * node_health
        )
        if score > 12:
            action = "Inspect immediately at the next safe stop; check for odor, smoke, leaks, loose shields, and hot-contact hazards."
        elif score > 7:
            action = "Schedule prompt inspection; compare against recent maintenance and recall status."
        elif score > 4:
            action = "Monitor; re-evaluate after stable drive cycle."
        else:
            action = "No FireCSI-specific action; continue normal inspection schedule."
        return ZoneEvidence(zone, float(score), float(thermal_residual), float(rattle_index),
                            float(liquid_proxy), float(node_health), list(top_links), action)
```

## 7. Validation Plan

A safe validation plan includes:

1. **Thermal bench tests:** heat shields, exhaust coupons, and brackets under controlled heating and vibration.
2. **Fluid proxy tests:** water and nonflammable surrogate fluids in controlled trays to measure CSI sensitivity to liquid presence. Do not use uncontrolled fuel spills.
3. **Vehicle lift tests:** safe engine-idle and RPM sweeps with known shield states.
4. **Road tests:** normal driving to build baselines across weather, load, and speed.
5. **Maintenance correlation:** labels from inspections: loose shields, cracked hangers, fuel odor reports, seepage evidence, injector or line replacements, exhaust leaks.
6. **Recall correlation:** fleet systems can increase inspection priority for vehicles in known fire-risk recall populations.

## 8. Alert Philosophy

FireCSI should use conservative language:

- “abnormal underbody thermal-mechanical signature,” not “fuel leak detected”;
- “possible exhaust shield looseness,” not “fire imminent”;
- “inspect fuel/exhaust zone,” not “vehicle safe.”

A simple Bayesian update can combine evidence:

\[
\log\frac{P(F_z|E_{1:n})}{1-P(F_z|E_{1:n})}=\log\frac{P(F_z)}{1-P(F_z)}+\sum_i\log\frac{P(E_i|F_z)}{P(E_i|\neg F_z)}.
\]

Here \(F_z\) is a fire-relevant fault in zone \(z\), and \(E_i\) are independent or decorrelated evidence cues. The prior should depend on vehicle age, recall status, fuel type, operating environment, and maintenance history.

## 9. Deployment on Different Platforms

### 9.1 Trucks

Trucks have long frames, trailer connectors, auxiliary equipment, and high duty cycles. FireCSI can monitor fuel-tank regions, DEF/heater equipment, exhaust aftertreatment, wheel-end heat zones, and trailer wiring. For diesel trucks, aftertreatment systems create high temperatures and should be modeled with engine load and regeneration state where available.

### 9.2 Passenger Vehicles

Passenger vehicles have more controlled geometry but less room for added nodes. A few nodes in engine bay-adjacent safe locations, cabin, and rear body may provide coarse signatures. Integration with OBD, battery voltage, and existing temperature sensors improves reliability.

### 9.3 Motorcycles

Motorcycles expose exhaust and fuel routing, making CSI links easier to place, but rider body movement and lean angle are large confounders. A motorcycle prototype should include IMU data and avoid distracting the rider with low-confidence alerts.

### 9.4 Electric Vehicles and Hybrids

For EVs, the “fuel-line” portion is less relevant, but exhaust-free thermal and wiring monitoring may still matter: high-voltage harness routing, coolant lines, charging hardware, and battery-adjacent thermal signatures. Any EV monitoring must be isolated from high-voltage systems and certified by qualified engineers.

## 10. Limitations

FireCSI cannot replace smell, gas detection, pressure decay testing, thermal cameras, service inspections, recalls, or certified protection. It may miss leaks without RF-visible effects. It may confuse mud, water, cargo, road salt, or repairs with anomalies. Its highest-value role is fleet screening and inspection prioritization.

## 11. Conclusion

A distributed Wi‑Fi CSI network can plausibly detect some fire-prevention precursors through thermal-mechanical and dielectric proxies. Fuel and exhaust faults are safety-critical and chemically complex, so the system must remain an alert-only assistant. With rigorous validation, FireCSI could provide inexpensive early warnings for fleets, motorcycles, passenger vehicles, buses, and industrial equipment.

---

# Shared System Architecture for All Four Papers

## A. Vehicle Node Topology

A practical low-cost deployment includes:

- CSI-capable Wi‑Fi nodes in protected enclosures;
- gateway smartphone, rugged tablet, or embedded Linux device;
- optional CAN/OBD adapter for non-control telemetry;
- signed firmware and authenticated node identity;
- local inference with encrypted fleet upload;
- driver display with simple evidence and recommended action.

The topology graph is:

\[
\mathcal{G}=(\mathcal{V},\mathcal{E}),\quad \mathcal{V}=\{\mathrm{nodes}\},\quad \mathcal{E}=\{\mathrm{CSI\ links}\}.
\]

Each edge has a link quality state:

\[
q_{ij,t}=\sigma(w_1\mathrm{SNR}_{ij,t}+w_2\mathrm{CSIQual}_{ij,t}-w_3\mathrm{PER}_{ij,t}-w_4\mathrm{Missing}_{ij,t}).
\]

Failed nodes are reported as system faults:

\[
\mathrm{node\ fault}_{i,t}=\mathbb{1}[\mathrm{heartbeat}_{i,t}=0]\lor\mathbb{1}[V_{i,t}<V_{\min}]\lor\mathbb{1}[\mathrm{reset\ rate}_{i,t}>\tau_r].
\]

## B. Deployment Cost Model

Let \(N\) be node count, \(C_n\) node cost, \(C_h\) enclosure/harness cost, \(C_g\) gateway cost, and \(C_i\) installation cost:

\[
C_{total}=N(C_n+C_h)+C_g+C_i+C_{validation}.
\]

Hardware may be inexpensive, but validation and installation dominate for safety-critical applications. A research prototype can be cheap; a deployable product must budget for environmental sealing, EMC testing, cybersecurity, fleet support, liability, and regulatory review.

## C. Data Governance and Privacy

CSI can reveal motion patterns. A vehicle system should minimize privacy risk:

- store embeddings rather than raw CSI when possible;
- encrypt data in transit and at rest;
- separate driver identity from vehicle health data;
- retain raw data only for consented diagnostics;
- publish model cards describing limitations.

## D. Fleet Learning

A fleet model can learn across vehicles while preserving vehicle-specific baselines:

\[
\theta_v=\theta_0+\Delta\theta_v,
\quad
\Delta\theta_v\sim\mathcal{N}(0,\sigma_v^2I).
\]

This supports personalization without overfitting. Federated learning is possible:

\[
\theta^{(r+1)}=\sum_{v=1}^{V}\frac{n_v}{\sum_jn_j}\theta_v^{(r)}.
\]

## E. Driver Interface

A safe dashboard should not overload the driver. Suggested messages:

- **Brake:** “Brake anomaly trend detected at right rear axle. Inspect at next safe stop.”
- **Tire:** “Persistent tire vibration/pressure-loss proxy at trailer axle 2 left. Reduce speed and inspect when safe.”
- **Wiring:** “Electrical network/node brownout pattern detected near trailer harness. Inspect connector and wiring.”
- **Fuel/exhaust:** “Abnormal underbody thermal-mechanical signature. Check for odor, smoke, leaks, or loose exhaust shield when safe.”

The display should include confidence, duration, top evidence, and whether the RF network itself is healthy.

## F. Research Roadmap

1. **Phase 0 — Bench feasibility:** demonstrate that controlled pad thickness, tire pressure, harness motion, and heat-shield changes produce measurable CSI differences.
2. **Phase 1 — Single-vehicle prototype:** install nodes on one vehicle; collect months of normal operation.
3. **Phase 2 — Controlled faults:** introduce safe laboratory faults and compare against ground-truth sensors.
4. **Phase 3 — Fleet pilot:** deploy on a small fleet; track inspection yield and false-alert burden.
5. **Phase 4 — Certification path:** engage functional-safety, cybersecurity, vehicle EMC, and regulatory experts.

## G. Consolidated References and Source Notes

1. Federal Motor Carrier Safety Administration, *Report to Congress on the Large Truck Crash Causation Study*. The FMCSA report notes that brake problems were coded for almost 30% of trucks in the study. https://www.fmcsa.dot.gov/safety/research-and-analysis/report-congress-large-truck-crash-causation-study
2. Federal Motor Carrier Safety Administration, *Large Truck Crash Causation Study Analysis Brief*. The analysis brief identifies brake problems as the most frequently coded associated factor at 29%. https://www.fmcsa.dot.gov/safety/research-and-analysis/large-truck-crash-causation-study-analysis-brief
3. Espressif, *esp-csi*. Describes CSI as amplitude, phase, and signal-delay information useful for inferring physical environmental changes. https://github.com/espressif/esp-csi
4. Steven M. Hernandez, *ESP32 CSI Tool*. Provides research access to CSI from ESP32 microcontrollers. https://stevenmhernandez.github.io/ESP32-CSI-Tool/
5. Y. Ma et al., *WiFi Sensing with Channel State Information: A Survey*, ACM Computing Surveys, 2019. https://dl.acm.org/doi/fullHtml/10.1145/3310194
6. S. Mosleh et al., *Monitoring Respiratory Motion With Wi‑Fi CSI*, 2022. Demonstrates feasibility of CSI-based respiratory motion monitoring. https://pmc.ncbi.nlm.nih.gov/articles/PMC9830631/
7. X. Wang et al., *On CSI-Based Vital Sign Monitoring Using Commodity WiFi*. Discusses commodity Wi‑Fi CSI for respiration and heartbeat monitoring. https://www.eng.auburn.edu/~szm0001/papers/PhaseBeat_ACMHealth20.pdf
8. J. Sun et al., *Non-Contact Heart Rate Monitoring Method Based on Wi‑Fi Channel State Information*, Sensors, 2024. https://www.mdpi.com/1424-8220/24/7/2111
9. I. Guarino et al., *A Survey on CSI-based Wi‑Fi Sensing Datasets and Models with a Focus on Reproducibility*, Computer Communications, 2026. https://www.sciencedirect.com/science/article/pii/S0140366426000216
10. A survey on Wi‑Fi sensing generalizability, 2026. Notes that Wi‑Fi sensing performance can degrade under domain shifts across users, devices, and environments. https://arxiv.org/html/2503.08008v3
11. National Highway Traffic Safety Administration, *TireWise*. Notes that newer vehicles have TPMS but warnings activate when a tire is significantly underinflated and that regular checks remain important. https://www.nhtsa.gov/vehicle-safety/tires
12. National Highway Traffic Safety Administration, *Tire Pressure Maintenance — A Statistical Investigation*, DOT HS 811 086. Discusses underinflation as a safety hazard associated with blowouts and tire destruction. https://crashstats.nhtsa.dot.gov/Api/Public/ViewPublication/811086
13. National Highway Traffic Safety Administration tire brochure. Notes that radial tire underinflation is usually not possible to determine by visual inspection. https://www.nhtsa.gov/sites/nhtsa.gov/files/brochure.pdf
14. National Fire Protection Association, *Vehicle Fires Report*, 2024. Provides current public overview of highway vehicle fire problems. https://www.nfpa.org/education-and-research/research/nfpa-research/fire-statistical-reports/vehicle-fires
15. NHTSA consumer alert, Hyundai/Kia park-outside recall, 2023. Fire risk due to electrical short from brake-fluid leak. https://www.nhtsa.gov/press-releases/consumer-alert-kia-and-hyundai-park-outside
16. NHTSA/DEKRA ESV paper, *Post Collision Vehicle Fire Analysis*. Discusses fire spread promoted by damaged electrical components, combustible liquids, and thermal shields. https://www-nrd.nhtsa.dot.gov/departments/esv/22nd/files/22ESV-000315.pdf
17. NHTSA report, *An Assessment of Automotive Fuel System Fire Hazards*. Notes integrated analysis of electrical, fuel, and exhaust systems. https://www.mvfri.org/Library/NHTSA%20Reports/An%20Assessment%20Of%20Automotive%20Fuel%20System%20Fire%20Hazards.pdf
18. Federal Register, NHTSA, *Advanced Impaired Driving Prevention Technology*, 2024. Describes initiation of rulemaking to gather information for possible performance requirements. https://www.federalregister.gov/documents/2024/01/05/2023-27665/advanced-impaired-driving-prevention-technology
19. NHTSA, *Report to Congress: Advanced Impaired Driving Prevention Technology*, 2026. Notes continuing NHTSA work after the 2024 ANPRM. https://www.nhtsa.gov/sites/nhtsa.gov/files/2026-03/Report-to-Congress-Advanced-Impaired-Driving-Prevention-Technology.pdf

---

## Final Note

The idea is technically bold but not irrational. CSI is sensitive, low-cost, and software-defined; vehicle safety systems need exactly the kind of early anomaly visibility that cheap distributed sensing might provide. The hard part is not writing the first model. The hard part is proving reliability across weather, geometry, vehicle age, maintenance variation, road conditions, and rare dangerous faults. The right first milestone is a carefully instrumented prototype that gathers raw CSI, ground-truth inspection labels, and conventional sensor references for one wheel-end, one tire position, one harness zone, and one exhaust/fuel zone.



---

# Advanced Expanded Edition Supplement

**Version:** v2 advanced expansion  
**Date:** 2026-04-30  
**Purpose:** This supplement expands the original four-paper bundle into a more rigorous research manuscript set with deeper electromagnetic signal modeling, rotating machinery analysis, uncertainty-calibrated neural inference, fleet learning, validation protocols, and implementation-oriented Python reference code.

> **Safety boundary.** The system described here is an alert-only research and maintenance-screening layer. It must not command braking, steering, throttle, fuel shutoff, battery isolation, ignition lockout, or any other safety-critical actuator. A production version would require environmental validation, cybersecurity review, functional safety analysis, maintenance workflow design, regulatory review, and redundant conventional inspection/sensing pathways.

---

## V2 Shared Thesis

The central idea is to treat a vehicle not as a collection of isolated sensors, but as a **distributed RF-mechanical cavity**. Low-cost Wi‑Fi CSI nodes mounted around the chassis, wheel wells, axles, frame rails, fuel/exhaust corridors, cab, trailer, motorcycle frame, or rail bogie can observe changes in multipath. Those changes are not images. They are complex-valued perturbations of amplitude and phase across OFDM subcarriers and RF links. When fused across many links and conditioned on vehicle state, these perturbations can become a structural-health signal.

The vehicle state graph is:

\[
\mathcal{G}_t=(\mathcal{V},\mathcal{E}^{RF},\mathcal{E}^{mech},\mathcal{E}^{thermal},\mathcal{E}^{electrical}),
\]

where \(\mathcal{V}\) contains Wi‑Fi transceivers, brake assemblies, tire/wheel assemblies, harness branches, fuel lines, exhaust segments, heat shields, suspension components, and frame elements. RF edges are observed by CSI; mechanical, thermal, and electrical edges are latent couplings.

For link \(\ell=(i,j)\), subcarrier \(k\), and packet time \(t\):

\[
H_{\ell,k}(t)=\sum_{p=1}^{P_{\ell}}\alpha_{\ell,p}(t)\exp[-j2\pi f_k\tau_{\ell,p}(t)]+\eta_{\ell,k}(t).
\]

The observed tensor is:

\[
\mathbf{X}_t=
\left[
\Re H,\Im H,|H|,\sin(\angle H),\cos(\angle H),
\Delta_t |H|,
\sin(\Delta_t\angle H),
\cos(\Delta_t\angle H)
\right]_{t,\ell,k}.
\]

The desired latent state is:

\[
\mathbf{s}_t=
[\mathbf{s}^{brake}_t,\mathbf{s}^{tire}_t,\mathbf{s}^{wire}_t,\mathbf{s}^{fuel}_t,\mathbf{s}^{exhaust}_t,\mathbf{s}^{node}_t].
\]

A safe anomaly detector should estimate:

\[
P(\mathrm{inspect}\mid \mathbf{X}_{t-W:t},\mathbf{u}_{t-W:t},\mathbf{g},\mathrm{vehicle\_history}),
\]

not claim perfect diagnosis.

---

## Advanced Shared Signal Conditioning

### Phase calibration

Raw CSI phase includes clock offset, sampling frequency offset, packet timing offset, and hardware nonidealities. A practical per-packet subcarrier detrend is:

\[
\phi'_{\ell,k}(t)=\phi_{\ell,k}(t)-\left(a_{\ell,t}k+b_{\ell,t}\right),
\]

where \(a_{\ell,t}\) and \(b_{\ell,t}\) are fit with robust regression over valid subcarriers.

### Motion-conditioned residuals

Let \(\mathbf{u}_t=[v_t,\dot{v}_t,\omega_{wheel,t},p_{brake,t},T_{amb,t},load_t,yaw_t,pitch_t,road_t]\). Define expected normal CSI:

\[
\hat{\mathbf{X}}^{normal}_t = f_{\theta}^{normal}(\mathbf{u}_{t-W:t},\mathbf{g},\mathrm{vehicle\_id}).
\]

The normalized residual is:

\[
\mathbf{R}_t = \frac{\mathbf{X}_t-\hat{\mathbf{X}}^{normal}_t}{\hat{\boldsymbol{\sigma}}^{normal}_t+\epsilon}.
\]

This prevents false alerts from normal high-speed vibration, rough road, heavy payload, rain, braking downhill, trailer swaps, or motorcycle lean angle.

### Link observability

A component \(c\) is only detectable if it perturbs links that can see it. Define component-link sensitivity:

\[
S_{\ell,c,k}=\left|\frac{\partial H_{\ell,k}}{\partial q_c}\right|,
\]

where \(q_c\) is a component coordinate such as pad thickness, rotor runout, tire bulge amplitude, harness displacement, fuel-line swelling, exhaust hanger displacement, or heat-shield distance. Aggregate observability:

\[
\mathcal{O}(c)=\sum_{\ell=1}^{L}\sum_{k=1}^{K}w_{\ell,k}S^2_{\ell,c,k}.
\]

Node placement optimization:

\[
\max_{\mathbf{g}}\;\min_{c\in\mathcal{C}}\mathcal{O}(c;\mathbf{g})
-\lambda_{wire}C_{wire}(\mathbf{g})
-\lambda_{service}C_{service}(\mathbf{g})
-\lambda_{exposure}C_{weather}(\mathbf{g}).
\]

---

## Advanced Shared Neural Architecture

### Geometry-aware CSI transformer

Patch tokens are created over time, link, subcarrier, and antenna dimensions:

\[
\mathbf{e}_n=\mathrm{MLP}(\mathrm{patch}_n(\mathbf{X}))
+\mathbf{p}^{time}_n+\mathbf{p}^{link}_n+\mathbf{p}^{subcarrier}_n+\mathbf{p}^{geometry}_n.
\]

Attention is biased by vehicle geometry:

\[
\mathrm{Attn}(Q,K,V)=
\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d}}+B_{geo}+B_{component}\right)V.
\]

### Component graph neural network

Link embeddings are pooled into component embeddings, then passed over a topology graph:

\[
\mathbf{h}_{c}^{(r+1)}
=
\sigma\left(W_0\mathbf{h}_{c}^{(r)}
+
\sum_{m\in \mathcal{N}(c)}
\alpha_{cm}^{(r)}W_1\mathbf{h}_{m}^{(r)}
\right).
\]

### Multi-task loss

\[
\mathcal{L}=
\lambda_s\mathcal{L}_{supervised}
+\lambda_r\mathcal{L}_{reconstruction}
+\lambda_m\mathcal{L}_{masked\_subcarrier}
+\lambda_c\mathcal{L}_{contrastive}
+\lambda_d\mathcal{L}_{domain}
+\lambda_u\mathcal{L}_{uncertainty}
+\lambda_{safe}\mathcal{L}_{conservative}.
\]

### Conformal alert threshold

Given calibration scores \(A_i\):

\[
\tau_{\alpha}
=
\mathrm{Quantile}_{1-\alpha}
\{A_i:i\in\mathcal{C}_{cal}\},
\qquad
\mathrm{alert}_t=\mathbb{1}[A_t>\tau_{\alpha}].
\]

This makes false-alert control explicit.

---

# Paper I Advanced Expansion: Brake Pad, Rotor, Drum, Caliper, and Wheel-End Thermal Anomaly Detection

## I.A Research Question

Can a distributed Wi‑Fi CSI network detect early deviations in pads, drums, rotors, calipers, backing plates, chambers, pushrods, wheel-end bearings, brake dust shields, and axle structures before those deviations become hazardous? The proposed system does not need to identify every microscopic material defect. A valuable system can first detect that a specific vehicle zone has left its learned healthy manifold under comparable operating conditions.

Latent state:

\[
\mathbf{s}^{brake}_{a,w,t}=[d_{pad},r_{runout},e_{score},T_{rotor},T_{caliper},\mu_{fric},b_{drag},b_{imbalance},c_{crack}]
\]

The core prediction is:

\[
\hat{\mathbf{s}}_{t},\hat{\boldsymbol{\sigma}}_{t}
=
f_{\theta}(\mathbf{X}_{t-W:t},\mathbf{u}_{t-W:t},\mathbf{g},\mathcal{G})
\]

where uncertainty \(\hat{\boldsymbol{\sigma}}_t\) is a required output, not an optional diagnostic.

## I.B Target Failure Modes

The system is designed to screen for:

- pad thickness reduction and asymmetric wear
- rotor or drum scoring
- rotor runout or drum eccentricity
- dragging caliper or weak return spring
- overheated lining, glazing, cracking, or friction coefficient shift
- brake imbalance across paired wheels
- wheel-end vibration caused by looseness or bearing coupling

## I.C Physics and Signal Model

Wheel-order signatures are modeled by
\[
f_n(t)=n\frac{\omega_w(t)}{2\pi},\qquad n=1,2,\ldots
\]
and the angle-domain CSI residual spectrum is
\[
P_{\ell,k}(n)=\left|\sum_{m=0}^{M-1}r_{\ell,k}(\theta_m)\exp(-jn\theta_m)\right|^2.
\]
Brake heating follows
\[
C_b\frac{dT_b}{dt}=F_{pad}\mu r_{eff}\omega_w-hA(T_b-T_{amb})-\epsilon\sigma A(T_b^4-T_{amb}^4).
\]
A dragging brake has residual torque when command is near zero:
\[
P_{drag}\approx \tau_{res}\omega_w,\qquad \tau_{res}>0.
\]

The RF-observable residual is:

\[
\mathbf{r}^{(I)}_{t}
=
\mathbf{X}_{local,t}
-
\mathbb{E}_{\theta}\left[
\mathbf{X}_{local,t}\mid
\mathbf{u}_t,\mathbf{g},\mathrm{healthy},\mathrm{weather},\mathrm{payload}
\right].
\]

A persistent local anomaly is:

\[
A^{(I)}_{local}(t)
=
\sum_{\tau=t-W}^{t}
\mathbf{r}_{\tau}^{\top}
\Sigma^{-1}_{c(\tau)}
\mathbf{r}_{\tau},
\]

where \(c(\tau)\) is an operating-condition cluster. A global road shock should excite many zones at once; a component anomaly should remain spatially local and temporally persistent.

## I.D Feature Families

The advanced feature set includes:

- angle-domain order spectra
- cross-wheel differential latent heat
- braking-command conditioned residuals
- monotonic pad-wear estimates
- persistent release-lag signatures

A useful model should learn raw CSI embeddings but also expose interpretable diagnostic features. Interpretable features improve debugging, maintenance trust, and failure investigation.

## I.E Neural Model

For this paper, the component head is:

\[
\hat{\mathbf{y}}^{(I)}_{c,t}
=
\mathrm{Head}^{(I)}
\left(
\mathrm{GNN}
\left(
\mathrm{Transformer}_{CSI}(\mathbf{X}_{t-W:t},\mathbf{u}_{t-W:t},\mathbf{g})
\right)
\right).
\]

Use multi-objective training:

\[
\mathcal{L}^{(I)}
=
\lambda_1 \mathcal{L}_{cls}
+
\lambda_2 \mathcal{L}_{reg}
+
\lambda_3 \mathcal{L}_{recon}
+
\lambda_4 \mathcal{L}_{contrast}
+
\lambda_5 \mathcal{L}_{calibration}
+
\lambda_6 \mathcal{L}_{monotonic/temporal}.
\]

The contrastive term pushes different operating regimes apart while pulling repeated healthy observations together:

\[
\mathcal{L}_{NTXent}
=
-\log
\frac{\exp(\mathrm{sim}(z_i,z_i^+)/\tau)}
{\sum_j \exp(\mathrm{sim}(z_i,z_j)/\tau)}.
\]

## I.F Dataset and Ground Truth

Validation sources should include:

- caliper measurement of pad thickness
- thermal camera/thermocouple labels
- controlled runout rotors
- scored drums
- temporary accelerometers
- brake dyno and closed-track braking cycles

The model should be tested in four splits:

1. **within-vehicle split:** same vehicle, different days;
2. **cross-day split:** environmental drift;
3. **cross-vehicle split:** unseen vehicle of same type;
4. **cross-class split:** truck/passenger/motorcycle/bus/rail generalization where applicable.

## I.G Alert Logic

Alerting should be conservative:

\[
\mathrm{alert}_t =
\mathbb{1}
\left[
A_t>\tau_{\alpha}
\wedge
P(\mathrm{inspect}\mid X_t)>\rho
\wedge
\hat{\sigma}_t<\sigma_{max}
\wedge
\mathcal{O}(c)>\mathcal{O}_{min}
\right].
\]

If observability is low, the correct output is not "safe"; it is "insufficient observability—inspect conventionally."

## I.H Failure Modes and Mitigations

Likely failure modes include node movement, mud/ice buildup, aftermarket parts, trailer swaps, low packet rate, strong interference, rough-road false positives, and model overfitting. Mitigations include node self-localization, daily baseline checks, cross-link voting, service-reset workflows, robust calibration, and inspection-confirmed model updates only.

---

# Paper II Advanced Expansion: Hidden Tire Bubble, Belt Separation, Pressure Loss, and Retread Precursor Detection

## II.A Research Question

Can a distributed Wi‑Fi CSI network detect early deviations in tires, retreads, belts, sidewalls, wheels, valve stems, wheel wells, tire cavities, and suspension members before those deviations become hazardous? The proposed system does not need to identify every microscopic material defect. A valuable system can first detect that a specific vehicle zone has left its learned healthy manifold under comparable operating conditions.

Latent state:

\[
\mathbf{s}^{tire}_{w,t}=[P_t,T_t,A_{bulge},\theta_{bulge},k_{carcass},b_{bond},d_{tread},m_{imbalance},q_{retread}]
\]

The core prediction is:

\[
\hat{\mathbf{s}}_{t},\hat{\boldsymbol{\sigma}}_{t}
=
f_{\theta}(\mathbf{X}_{t-W:t},\mathbf{u}_{t-W:t},\mathbf{g},\mathcal{G})
\]

where uncertainty \(\hat{\boldsymbol{\sigma}}_t\) is a required output, not an optional diagnostic.

## II.B Target Failure Modes

The system is designed to screen for:

- underinflation that is not obvious visually
- internal belt separation
- sidewall or tread bubble formation
- retread bond degradation
- wheel imbalance and localized carcass stiffness change
- heat buildup from low pressure or overload
- rapidly changing tire structural signature after impact

## II.C Physics and Signal Model

A localized tire defect can be represented as
\[
\delta_{defect}(\theta,t)=A_b(t)\exp\left[-\frac{d_{circ}(\theta,\theta_b)^2}{2\sigma_b^2}\right].
\]
The rotating tire deformation field is
\[
r(\theta,t)=r_0+\delta_{load}(\theta,t)+\delta_{pressure}(\theta,t)+\delta_{defect}(\theta,t)+\epsilon(\theta,t).
\]
Tire heat evolution is
\[
C_T\frac{dT_T}{dt}=P_{hyst}(P,v,load)-h_TA_T(T_T-T_{amb}).
\]
Retread bond degradation can be modeled as
\[
b_{t+1}=b_t+\kappa_1\epsilon_{cyc,t}^{m}\exp\left(-\frac{E_a}{RT_t}\right)+\xi_t.
\]

The RF-observable residual is:

\[
\mathbf{r}^{(II)}_{t}
=
\mathbf{X}_{local,t}
-
\mathbb{E}_{\theta}\left[
\mathbf{X}_{local,t}\mid
\mathbf{u}_t,\mathbf{g},\mathrm{healthy},\mathrm{weather},\mathrm{payload}
\right].
\]

A persistent local anomaly is:

\[
A^{(II)}_{local}(t)
=
\sum_{\tau=t-W}^{t}
\mathbf{r}_{\tau}^{\top}
\Sigma^{-1}_{c(\tau)}
\mathbf{r}_{\tau},
\]

where \(c(\tau)\) is an operating-condition cluster. A global road shock should excite many zones at once; a component anomaly should remain spatially local and temporally persistent.

## II.D Feature Families

The advanced feature set includes:

- wheel-synchronous CSI modulation
- rotational coherence
- localized link residuals
- survival-risk hazard head
- pressure-conditioned vibration residuals

A useful model should learn raw CSI embeddings but also expose interpretable diagnostic features. Interpretable features improve debugging, maintenance trust, and failure investigation.

## II.E Neural Model

For this paper, the component head is:

\[
\hat{\mathbf{y}}^{(II)}_{c,t}
=
\mathrm{Head}^{(II)}
\left(
\mathrm{GNN}
\left(
\mathrm{Transformer}_{CSI}(\mathbf{X}_{t-W:t},\mathbf{u}_{t-W:t},\mathbf{g})
\right)
\right).
\]

Use multi-objective training:

\[
\mathcal{L}^{(II)}
=
\lambda_1 \mathcal{L}_{cls}
+
\lambda_2 \mathcal{L}_{reg}
+
\lambda_3 \mathcal{L}_{recon}
+
\lambda_4 \mathcal{L}_{contrast}
+
\lambda_5 \mathcal{L}_{calibration}
+
\lambda_6 \mathcal{L}_{monotonic/temporal}.
\]

The contrastive term pushes different operating regimes apart while pulling repeated healthy observations together:

\[
\mathcal{L}_{NTXent}
=
-\log
\frac{\exp(\mathrm{sim}(z_i,z_i^+)/\tau)}
{\sum_j \exp(\mathrm{sim}(z_i,z_j)/\tau)}.
\]

## II.F Dataset and Ground Truth

Validation sources should include:

- tire dynamometer
- known pressure/load/speed matrix
- nondestructive inspection labels
- safe lab retread samples
- thermal imagery
- closed-track shadow mode

The model should be tested in four splits:

1. **within-vehicle split:** same vehicle, different days;
2. **cross-day split:** environmental drift;
3. **cross-vehicle split:** unseen vehicle of same type;
4. **cross-class split:** truck/passenger/motorcycle/bus/rail generalization where applicable.

## II.G Alert Logic

Alerting should be conservative:

\[
\mathrm{alert}_t =
\mathbb{1}
\left[
A_t>\tau_{\alpha}
\wedge
P(\mathrm{inspect}\mid X_t)>\rho
\wedge
\hat{\sigma}_t<\sigma_{max}
\wedge
\mathcal{O}(c)>\mathcal{O}_{min}
\right].
\]

If observability is low, the correct output is not "safe"; it is "insufficient observability—inspect conventionally."

## II.H Failure Modes and Mitigations

Likely failure modes include node movement, mud/ice buildup, aftermarket parts, trailer swaps, low packet rate, strong interference, rough-road false positives, and model overfitting. Mitigations include node self-localization, daily baseline checks, cross-link voting, service-reset workflows, robust calibration, and inspection-confirmed model updates only.

---

# Paper III Advanced Expansion: Vehicle Wiring, Harness, Connector, Ground, and Intermittent Electrical Anomaly Detection

## III.A Research Question

Can a distributed Wi‑Fi CSI network detect early deviations in harness trunks, connectors, grounds, battery lines, trailer connectors, lighting circuits, sensor branches, ECU power lines, frame pass-throughs, and auxiliary wiring before those deviations become hazardous? The proposed system does not need to identify every microscopic material defect. A valuable system can first detect that a specific vehicle zone has left its learned healthy manifold under comparable operating conditions.

Latent state:

\[
\mathbf{s}^{wire}_{b,t}=[R_{contact},R_{insulation},C_{parasitic},L_{loop},I_{load},T_{wire},m_{moisture},d_{chafe},a_{arc},v_{connector}]
\]

The core prediction is:

\[
\hat{\mathbf{s}}_{t},\hat{\boldsymbol{\sigma}}_{t}
=
f_{\theta}(\mathbf{X}_{t-W:t},\mathbf{u}_{t-W:t},\mathbf{g},\mathcal{G})
\]

where uncertainty \(\hat{\boldsymbol{\sigma}}_t\) is a required output, not an optional diagnostic.

## III.B Target Failure Modes

The system is designed to screen for:

- high-resistance connection heating
- connector fretting corrosion
- intermittent open caused by vibration
- insulation abrasion and chafing
- moisture ingress changing dielectric properties
- arc-like RF/noise transient
- node brownout or packet timing anomaly caused by power instability

## III.C Physics and Signal Model

High-resistance heating is
\[
P_{fault}=I^2R_{fault}.
\]
The local wire temperature evolves as
\[
C_w\frac{dT_w}{dt}=I^2R_{fault}-hA(T_w-T_{amb})-\frac{T_w-T_{sink}}{R_{th}}.
\]
An arc-risk count model can be written
\[
N(t)\sim\mathrm{Poisson}(\lambda_t),
\quad
\log\lambda_t=\beta_0+\beta_1I_t+\beta_2humidity_t+\beta_3vibration_t+\beta_4A^{CSI}_t+\beta_5PER_t.
\]
Sparse branch localization is
\[
\min_{\mathbf{a}\ge0}\|\mathbf{r}-M\mathbf{a}\|_2^2+\lambda\|\mathbf{a}\|_1.
\]

The RF-observable residual is:

\[
\mathbf{r}^{(III)}_{t}
=
\mathbf{X}_{local,t}
-
\mathbb{E}_{\theta}\left[
\mathbf{X}_{local,t}\mid
\mathbf{u}_t,\mathbf{g},\mathrm{healthy},\mathrm{weather},\mathrm{payload}
\right].
\]

A persistent local anomaly is:

\[
A^{(III)}_{local}(t)
=
\sum_{\tau=t-W}^{t}
\mathbf{r}_{\tau}^{\top}
\Sigma^{-1}_{c(\tau)}
\mathbf{r}_{\tau},
\]

where \(c(\tau)\) is an operating-condition cluster. A global road shock should excite many zones at once; a component anomaly should remain spatially local and temporally persistent.

## III.D Feature Families

The advanced feature set includes:

- load-synchronous local CSI residuals
- packet error and timing jitter
- node voltage telemetry
- sparse branch localization
- intermittent-event transformer embeddings

A useful model should learn raw CSI embeddings but also expose interpretable diagnostic features. Interpretable features improve debugging, maintenance trust, and failure investigation.

## III.E Neural Model

For this paper, the component head is:

\[
\hat{\mathbf{y}}^{(III)}_{c,t}
=
\mathrm{Head}^{(III)}
\left(
\mathrm{GNN}
\left(
\mathrm{Transformer}_{CSI}(\mathbf{X}_{t-W:t},\mathbf{u}_{t-W:t},\mathbf{g})
\right)
\right).
\]

Use multi-objective training:

\[
\mathcal{L}^{(III)}
=
\lambda_1 \mathcal{L}_{cls}
+
\lambda_2 \mathcal{L}_{reg}
+
\lambda_3 \mathcal{L}_{recon}
+
\lambda_4 \mathcal{L}_{contrast}
+
\lambda_5 \mathcal{L}_{calibration}
+
\lambda_6 \mathcal{L}_{monotonic/temporal}.
\]

The contrastive term pushes different operating regimes apart while pulling repeated healthy observations together:

\[
\mathcal{L}_{NTXent}
=
-\log
\frac{\exp(\mathrm{sim}(z_i,z_i^+)/\tau)}
{\sum_j \exp(\mathrm{sim}(z_i,z_j)/\tau)}.
\]

## III.F Dataset and Ground Truth

Validation sources should include:

- harness shaker table
- controlled high-resistance joints
- moisture fixtures
- safe low-energy arc simulators
- thermal labels
- connector-cycle experiments

The model should be tested in four splits:

1. **within-vehicle split:** same vehicle, different days;
2. **cross-day split:** environmental drift;
3. **cross-vehicle split:** unseen vehicle of same type;
4. **cross-class split:** truck/passenger/motorcycle/bus/rail generalization where applicable.

## III.G Alert Logic

Alerting should be conservative:

\[
\mathrm{alert}_t =
\mathbb{1}
\left[
A_t>\tau_{\alpha}
\wedge
P(\mathrm{inspect}\mid X_t)>\rho
\wedge
\hat{\sigma}_t<\sigma_{max}
\wedge
\mathcal{O}(c)>\mathcal{O}_{min}
\right].
\]

If observability is low, the correct output is not "safe"; it is "insufficient observability—inspect conventionally."

## III.H Failure Modes and Mitigations

Likely failure modes include node movement, mud/ice buildup, aftermarket parts, trailer swaps, low packet rate, strong interference, rough-road false positives, and model overfitting. Mitigations include node self-localization, daily baseline checks, cross-link voting, service-reset workflows, robust calibration, and inspection-confirmed model updates only.

---

# Paper IV Advanced Expansion: Fuel-Line, Exhaust, Heat-Shield, Hose, Hanger, and Fire-Prevention Monitoring

## IV.A Research Question

Can a distributed Wi‑Fi CSI network detect early deviations in fuel hoses, fuel rails, clamps, exhaust pipes, catalytic converters, aftertreatment systems, heat shields, hangers, wiring near heat, and combustible-adjacent zones before those deviations become hazardous? The proposed system does not need to identify every microscopic material defect. A valuable system can first detect that a specific vehicle zone has left its learned healthy manifold under comparable operating conditions.

Latent state:

\[
\mathbf{s}^{fire}_{z,t}=[T_z,F_z,E_z,G_z,q_{shield},x_{hanger},m_{seep},a_{leak},d_{clearance},R_{fire}]
\]

The core prediction is:

\[
\hat{\mathbf{s}}_{t},\hat{\boldsymbol{\sigma}}_{t}
=
f_{\theta}(\mathbf{X}_{t-W:t},\mathbf{u}_{t-W:t},\mathbf{g},\mathcal{G})
\]

where uncertainty \(\hat{\boldsymbol{\sigma}}_t\) is a required output, not an optional diagnostic.

## IV.B Target Failure Modes

The system is designed to screen for:

- fuel hose swelling, clamp movement, or chafing
- small seep or residue changing local dielectric properties
- exhaust hanger breakage and pipe displacement
- exhaust leak aimed toward vulnerable material
- heat shield loosening or missing shield signature
- thermal coupling between exhaust, wiring, tire, fuel, and body zones
- combined heat plus fuel/vapor plus electrical anomaly risk

## IV.C Physics and Signal Model

A zone-level fire-risk field is
\[
\Psi_{fire}(\mathbf{r},t)=
\sum_iK_T(\mathbf{r},\mathbf{r}_i)\hat{T}_i(t)
+\sum_jK_F(\mathbf{r},\mathbf{r}_j)\hat{m}^{fuel}_j(t)
+\sum_kK_E(\mathbf{r},\mathbf{r}_k)\hat{a}^{elec}_k(t).
\]
Discrete vehicle-zone risk is
\[
R_{fire}(t)=\sum_{z=1}^{Z}w_z\sigma(T_z+\alpha F_z+\beta E_z+\gamma G_z-\tau_z).
\]
A broken exhaust hanger changes resonance:
\[
\omega_n'=\sqrt{\frac{k-\Delta k}{m}}.
\]
A fuel film changes effective permittivity:
\[
\epsilon_{eff}=\epsilon_{air}(1-\rho)+\epsilon_{film}\rho.
\]

The RF-observable residual is:

\[
\mathbf{r}^{(IV)}_{t}
=
\mathbf{X}_{local,t}
-
\mathbb{E}_{\theta}\left[
\mathbf{X}_{local,t}\mid
\mathbf{u}_t,\mathbf{g},\mathrm{healthy},\mathrm{weather},\mathrm{payload}
\right].
\]

A persistent local anomaly is:

\[
A^{(IV)}_{local}(t)
=
\sum_{\tau=t-W}^{t}
\mathbf{r}_{\tau}^{\top}
\Sigma^{-1}_{c(\tau)}
\mathbf{r}_{\tau},
\]

where \(c(\tau)\) is an operating-condition cluster. A global road shock should excite many zones at once; a component anomaly should remain spatially local and temporally persistent.

## IV.D Feature Families

The advanced feature set includes:

- engine-order exhaust signatures
- hanger resonance shifts
- fuel-corridor dielectric residuals
- heat-shield geometry residuals
- multi-zone fire-risk fusion

A useful model should learn raw CSI embeddings but also expose interpretable diagnostic features. Interpretable features improve debugging, maintenance trust, and failure investigation.

## IV.E Neural Model

For this paper, the component head is:

\[
\hat{\mathbf{y}}^{(IV)}_{c,t}
=
\mathrm{Head}^{(IV)}
\left(
\mathrm{GNN}
\left(
\mathrm{Transformer}_{CSI}(\mathbf{X}_{t-W:t},\mathbf{u}_{t-W:t},\mathbf{g})
\right)
\right).
\]

Use multi-objective training:

\[
\mathcal{L}^{(IV)}
=
\lambda_1 \mathcal{L}_{cls}
+
\lambda_2 \mathcal{L}_{reg}
+
\lambda_3 \mathcal{L}_{recon}
+
\lambda_4 \mathcal{L}_{contrast}
+
\lambda_5 \mathcal{L}_{calibration}
+
\lambda_6 \mathcal{L}_{monotonic/temporal}.
\]

The contrastive term pushes different operating regimes apart while pulling repeated healthy observations together:

\[
\mathcal{L}_{NTXent}
=
-\log
\frac{\exp(\mathrm{sim}(z_i,z_i^+)/\tau)}
{\sum_j \exp(\mathrm{sim}(z_i,z_j)/\tau)}.
\]

## IV.F Dataset and Ground Truth

Validation sources should include:

- safe inert-flow exhaust leak analogs
- hanger displacement rig
- heat-shield removal/replacement tests
- fuel-line mockups using safe surrogate fluids
- thermal imaging
- closed-track persistence tests

The model should be tested in four splits:

1. **within-vehicle split:** same vehicle, different days;
2. **cross-day split:** environmental drift;
3. **cross-vehicle split:** unseen vehicle of same type;
4. **cross-class split:** truck/passenger/motorcycle/bus/rail generalization where applicable.

## IV.G Alert Logic

Alerting should be conservative:

\[
\mathrm{alert}_t =
\mathbb{1}
\left[
A_t>\tau_{\alpha}
\wedge
P(\mathrm{inspect}\mid X_t)>\rho
\wedge
\hat{\sigma}_t<\sigma_{max}
\wedge
\mathcal{O}(c)>\mathcal{O}_{min}
\right].
\]

If observability is low, the correct output is not "safe"; it is "insufficient observability—inspect conventionally."

## IV.H Failure Modes and Mitigations

Likely failure modes include node movement, mud/ice buildup, aftermarket parts, trailer swaps, low packet rate, strong interference, rough-road false positives, and model overfitting. Mitigations include node self-localization, daily baseline checks, cross-link voting, service-reset workflows, robust calibration, and inspection-confirmed model updates only.

---



# Advanced Shared Python Reference Implementation

The following code is not vehicle-certified software. It is a research-grade skeleton for offline experiments. It assumes CSI collection, time synchronization, vehicle metadata logging, and ground-truth labeling are handled by separate acquisition software.

```python
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import numpy as np

@dataclass
class VehicleCSIConfig:
    data_root: Path
    sample_rate_hz: float = 200.0
    window_seconds: float = 4.0
    stride_seconds: float = 1.0
    max_links: int = 28
    subcarriers: int = 64
    feature_channels: int = 8
    context_dim: int = 16
    d_model: int = 256
    components: int = 96

class CSIPreprocessor:
    def __init__(self, eps: float = 1e-8):
        self.eps = eps

    def transform(self, csi_complex: np.ndarray) -> np.ndarray:
        """
        Convert complex CSI [T,L,K] into feature tensor [T,L,K,C].

        Channels:
        0 real
        1 imaginary
        2 robust amplitude dB
        3 sin phase
        4 cos phase
        5 amplitude derivative
        6 sin phase derivative
        7 cos phase derivative
        """
        if csi_complex.ndim != 3:
            raise ValueError("expected complex CSI shaped [time, links, subcarriers]")
        amp = np.abs(csi_complex)
        amp_db = 20.0 * np.log10(amp + self.eps)
        amp_db = self._robust_scale(amp_db)
        phase = self._clean_phase(csi_complex)
        d_amp = np.gradient(amp_db, axis=0)
        d_phase = np.gradient(phase, axis=0)

        feat = np.stack(
            [
                np.real(csi_complex),
                np.imag(csi_complex),
                amp_db,
                np.sin(phase),
                np.cos(phase),
                d_amp,
                np.sin(d_phase),
                np.cos(d_phase),
            ],
            axis=-1,
        )
        return np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def _clean_phase(self, csi_complex: np.ndarray) -> np.ndarray:
        phase = np.unwrap(np.angle(csi_complex), axis=-1)
        T, L, K = phase.shape
        x = np.arange(K, dtype=np.float64)
        X = np.vstack([x, np.ones_like(x)]).T
        pinv = np.linalg.pinv(X)
        cleaned = np.empty_like(phase)
        for t in range(T):
            for l in range(L):
                a, b = pinv @ phase[t, l]
                cleaned[t, l] = phase[t, l] - (a * x + b)
        return cleaned

    def _robust_scale(self, x: np.ndarray) -> np.ndarray:
        med = np.median(x, axis=0, keepdims=True)
        mad = np.median(np.abs(x - med), axis=0, keepdims=True)
        return (x - med) / (1.4826 * mad + self.eps)
```

```python
import torch
from torch import nn
import torch.nn.functional as F

class GeometryAwareCSITransformer(nn.Module):
    def __init__(self, links: int, subcarriers: int, channels: int, context_dim: int, d_model: int = 256):
        super().__init__()
        self.links = links
        self.subcarriers = subcarriers
        self.input_proj = nn.Linear(channels, d_model)
        self.link_embed = nn.Embedding(links, d_model)
        self.sub_embed = nn.Embedding(subcarriers, d_model)
        self.context_proj = nn.Sequential(
            nn.Linear(context_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=8,
            dim_feedforward=1024,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=6)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """
        x: [B,T,L,K,C]
        context: [B,T,Dc]
        returns per-link embeddings [B,L,D]
        """
        B, T, L, K, C = x.shape
        z = self.input_proj(x)
        link_ids = torch.arange(L, device=x.device)
        sub_ids = torch.arange(K, device=x.device)
        z = z + self.link_embed(link_ids)[None, None, :, None, :]
        z = z + self.sub_embed(sub_ids)[None, None, None, :, :]
        z = z + self.context_proj(context)[:, :, None, None, :]

        # For a very large vehicle, replace this with factorized attention.
        tokens = z.reshape(B, T * L * K, -1)
        enc = self.encoder(tokens)
        enc = self.norm(enc).reshape(B, T, L, K, -1)
        return enc.mean(dim=(1, 3))
```

```python
class ComponentGraphLayer(nn.Module):
    def __init__(self, d_model: int, edge_dim: int):
        super().__init__()
        self.msg = nn.Sequential(
            nn.Linear(2 * d_model + edge_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.gate = nn.Sequential(
            nn.Linear(2 * d_model + edge_dim, 1),
            nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index
        pair = torch.cat([h[:, src], h[:, dst], edge_attr[None].expand(h.shape[0], -1, -1)], dim=-1)
        m = self.msg(pair) * self.gate(pair)
        agg = torch.zeros_like(h)
        agg.index_add_(1, dst, m)
        return self.norm(h + agg)

class ComponentGNN(nn.Module):
    def __init__(self, d_model: int, edge_dim: int, layers: int = 3):
        super().__init__()
        self.layers = nn.ModuleList([ComponentGraphLayer(d_model, edge_dim) for _ in range(layers)])

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)
        return h
```

```python
class BrakeHealthHead(nn.Module):
    def __init__(self, d_model: int, hidden: int = 256):
        super().__init__()
        self.shared = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.pad_mm = nn.Linear(hidden, 2)
        self.temp_latent = nn.Linear(hidden, 2)
        self.defect_logits = nn.Linear(hidden, 5)
        self.urgency_logits = nn.Linear(hidden, 4)

    def forward(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.shared(h)
        pad = self.pad_mm(z)
        temp = self.temp_latent(z)
        return {
            "pad_mm_mu": F.softplus(pad[..., 0]),
            "pad_mm_logvar": pad[..., 1].clamp(-8, 6),
            "temp_mu": temp[..., 0],
            "temp_logvar": temp[..., 1].clamp(-8, 6),
            "defect_logits": self.defect_logits(z),
            "urgency_logits": self.urgency_logits(z),
        }

class TireSurvivalHead(nn.Module):
    def __init__(self, d_model: int, horizons: int = 12):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 256),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(256, 256),
            nn.GELU(),
        )
        self.hazard = nn.Linear(256, horizons)
        self.defect_logits = nn.Linear(256, 6)

    def forward(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.net(h)
        hazard = torch.sigmoid(self.hazard(z))
        survival = torch.cumprod(1.0 - hazard.clamp(1e-5, 1 - 1e-5), dim=-1)
        return {"hazard": hazard, "survival": survival, "defect_logits": self.defect_logits(z)}
```

```python
class VehicleAnomalyModel(nn.Module):
    def __init__(
        self,
        links: int,
        subcarriers: int,
        channels: int,
        context_dim: int,
        components: int,
        edge_dim: int,
        d_model: int = 256,
    ):
        super().__init__()
        self.encoder = GeometryAwareCSITransformer(links, subcarriers, channels, context_dim, d_model)
        self.link_to_component = nn.Linear(links, components, bias=False)
        self.gnn = ComponentGNN(d_model, edge_dim)
        self.brake = BrakeHealthHead(d_model)
        self.tire = TireSurvivalHead(d_model)
        self.wire_logits = nn.Linear(d_model, 4)
        self.fuel_logits = nn.Linear(d_model, 3)
        self.exhaust_logits = nn.Linear(d_model, 4)
        self.node_health = nn.Linear(d_model, 3)

    def forward(self, x: torch.Tensor, context: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor):
        link_h = self.encoder(x, context)
        W = torch.softmax(self.link_to_component.weight.T, dim=0)
        comp_h = torch.einsum("bld,lc->bcd", link_h, W)
        comp_h = self.gnn(comp_h, edge_index, edge_attr)
        return {
            "brake": self.brake(comp_h),
            "tire": self.tire(comp_h),
            "wire_logits": self.wire_logits(comp_h),
            "fuel_logits": self.fuel_logits(comp_h),
            "exhaust_logits": self.exhaust_logits(comp_h),
            "node_health_logits": self.node_health(comp_h),
            "embedding": comp_h,
        }
```

```python
class ConformalThreshold:
    def __init__(self, alpha: float = 0.01):
        self.alpha = alpha
        self.threshold_: Optional[float] = None

    def fit(self, scores: np.ndarray):
        scores = np.asarray(scores, dtype=float)
        if len(scores) < 50:
            raise ValueError("calibration set too small for a useful threshold")
        n = len(scores)
        q = min(max(np.ceil((n + 1) * (1 - self.alpha)) / n, 0.0), 1.0)
        self.threshold_ = float(np.quantile(scores, q, method="higher"))
        return self

    def predict(self, scores: np.ndarray) -> np.ndarray:
        if self.threshold_ is None:
            raise RuntimeError("fit first")
        return np.asarray(scores, dtype=float) > self.threshold_
```

```python
class BoundedVehicleAdapter(nn.Module):
    """
    Fleet learning without unsafe drift:
    a locked base model may receive a small bounded correction after
    inspection-confirmed labels. Unverified data should not silently
    reduce alert sensitivity.
    """
    def __init__(self, d_model: int, output_dim: int, max_norm: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.Tanh(),
            nn.Linear(64, output_dim),
        )
        self.max_norm = max_norm

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        delta = self.net(z)
        norm = delta.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        scale = torch.clamp(self.max_norm / norm, max=1.0)
        return delta * scale
```

---

# Advanced Validation Roadmap

## Phase 0 — Bench Feasibility

Use static mockups and controlled perturbations. Pass criterion:

\[
\mathrm{SPR}=10\log_{10}
\frac{\mathbb{E}\|X_{perturbed}-X_{baseline}\|^2}
{\mathbb{E}\|X_{baseline}-X_{repeat}\|^2}>6\mathrm{dB}.
\]

## Phase 1 — Rig and Dynamometer Testing

- Brake dyno: heat, pad thickness, scoring, drag, rotor runout.
- Tire dyno: pressure, load, speed, safe defect samples.
- Harness shaker: intermittent connectors, high-resistance joints, moisture fixtures.
- Exhaust/fuel mockups: safe surrogate fluids, inert-flow leak analogs, hanger displacement, heat-shield geometry.

## Phase 2 — Closed-Track Vehicle Testing

- Multiple speeds, payloads, road textures, wet/dry conditions.
- Temporary conventional sensors used as ground truth.
- CSI nodes installed in serviceable weatherproof positions.
- Public-road hazard injection avoided.

## Phase 3 — Fleet Shadow Mode

- System logs predictions without driver-facing alerts.
- Compare predictions to maintenance outcomes.
- Estimate false alerts per 10,000 miles, missed findings, time-to-detection, and cross-vehicle degradation.

## Phase 4 — Advisory Deployment

- Driver and fleet alerts are advisory.
- Alert message includes zone, confidence, evidence, and recommended inspection.
- Model updates require inspection-confirmed labels.

---

# Driver/Fleet Alert Schema

```json
{
  "timestamp": "2026-04-30T14:22:03Z",
  "vehicle_id": "truck_017",
  "zone": "trailer_axle_2_left_outer",
  "system": "brake_tire_wheel_end",
  "risk_level": "inspect_soon",
  "confidence": 0.91,
  "evidence": {
    "wheel_synchronous_order_1x": 2.4,
    "thermal_latent_delta": 1.1,
    "cross_wheel_locality": 3.8,
    "model_uncertainty": 0.12
  },
  "recommended_action": "Inspect at next safe stop; verify tire pressure, brake drag, pad or lining condition, and hub temperature.",
  "control_action": "none"
}
```

---

# Cybersecurity, Privacy, and Model-Poisoning Controls

Because the system is radio-based, the threat model includes packet spoofing, replay, false alert injection, denial of service, compromised node firmware, and model poisoning. Mitigations include signed firmware, secure boot where supported, key rotation, local inference, replay protection, encrypted telemetry, node self-diagnostics, and inspection-confirmed model updates.

A safe production policy is:

\[
\mathrm{NoActuation} = \mathrm{true}
\]

unless an independent certified safety controller authorizes an action. The CSI model should be treated as a maintenance signal, not an actuator authority.

---

# Expanded References

1. FMCSA, *Large Truck Crash Causation Study Analysis Brief*. https://www.fmcsa.dot.gov/safety/research-and-analysis/large-truck-crash-causation-study-analysis-brief  
2. FMCSA, *Report to Congress on the Large Truck Crash Causation Study*. https://www.fmcsa.dot.gov/safety/research-and-analysis/report-congress-large-truck-crash-causation-study  
3. Espressif, *esp-csi: Applications based on Wi‑Fi CSI*. https://github.com/espressif/esp-csi  
4. Steven M. Hernandez, *ESP32 CSI Tool*. https://stevenmhernandez.github.io/ESP32-CSI-Tool/  
5. Steven M. Hernandez, *ESP32-CSI-Tool GitHub repository*. https://github.com/StevenMHernandez/ESP32-CSI-Tool  
6. Nexmon CSI, *Channel State Information Extractor*. https://github.com/seemoo-lab/nexmon_csi  
7. Tsinghua Wireless Sensing Tutorial, *Understanding CSI*. https://tns.thss.tsinghua.edu.cn/wst/docs/pre/  
8. NHTSA, *TireWise / Tire Safety Ratings and Awareness*. https://www.nhtsa.gov/vehicle-safety/tires  
9. NHTSA, *Tire Safety brochure*. https://www.nhtsa.gov/sites/nhtsa.gov/files/brochure.pdf  
10. Wang et al., *Solving the WiFi Sensing Dilemma in Reality Leveraging Conformal Prediction*. https://www.winlab.rutgers.edu/~yychen/papers/Solving%20the%20WiFi%20Sensing%20Dilemma%20in%20Reality%20Leveraging%20Conformal%20Prediction.pdf  
11. Soltanaghaei et al., *Robust and Practical WiFi Human Sensing Using On-device Learning with Domain Adaptation*. https://elahe.web.illinois.edu/Elahe%20Soltan_files/papers/Buildsys20_MWiFi_CameraReady.pdf  
12. Colorado DOT/FHWA-related study, *Using Infrared Technology to Detect Hot or Defective Brakes on Trucks*. https://hermes.cde.state.co.us/islandora/object/co%3A5079/datastream/OBJ/download/Using_infrared_technology_to_detect_hot_or_defective_brakes_on_trucks.pdf  

---

# Final V2 Technical Position

The strongest near-term product shape is not a magical scanner that replaces all sensors. The strongest near-term shape is:

\[
\text{low-cost distributed Wi‑Fi CSI}
\rightarrow
\text{localized anomaly signal}
\rightarrow
\text{calibrated inspection alert}
\rightarrow
\text{maintenance before failure}.
\]

That path preserves the life-safety value of the invention while respecting the realities of RF sensing, domain shift, road noise, vehicle variation, and certification.
