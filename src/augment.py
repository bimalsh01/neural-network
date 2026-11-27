"""On-the-fly data augmentation for inertial time series.

Augmentation is applied to each *training* mini-batch only (never to validation
or test data). Each transform imitates a real source of variation between people
and recordings, so the networks learn features that are robust to it:

* scaling  - a random gain per channel imitates differences in body size, walking
             intensity and sensor calibration;
* jitter   - additive Gaussian noise imitates sensor noise;
* time shift - a small random shift (with edge padding) imitates the arbitrary
             position of the 2.56 s window relative to the gait cycle.

All operations are vectorised on the tensor, so they run on the GPU if one is used.
"""
import torch


def augment_batch(x: torch.Tensor, scale: float = 0.1, jitter: float = 0.05,
                  max_shift: int = 8, n_noise: int | None = None) -> torch.Tensor:
    """Augment a batch of shape (B, C, T) that is already z-score normalised.

    ``n_noise`` limits scaling and jitter to the first ``n_noise`` channels (the
    raw sensor channels); derived channels such as gravity direction or constant
    summary features are left untouched. The time shift is applied to all channels
    so that raw and derived channels stay aligned. ``None`` = all channels.
    """
    B, C, T = x.shape
    k = C if n_noise is None else n_noise
    if scale > 0 or jitter > 0:
        raw = x[:, :k]
        if scale > 0:
            raw = raw * (1.0 + scale * torch.randn(B, k, 1, device=x.device))
        if jitter > 0:
            raw = raw + jitter * torch.randn_like(raw)
        x = raw if k == C else torch.cat([raw, x[:, k:]], dim=1)
    if max_shift > 0:
        shifts = torch.randint(-max_shift, max_shift + 1, (B, 1), device=x.device)
        idx = (torch.arange(T, device=x.device).unsqueeze(0) - shifts).clamp(0, T - 1)
        x = x.gather(2, idx.unsqueeze(1).expand(B, C, T))
    return x
