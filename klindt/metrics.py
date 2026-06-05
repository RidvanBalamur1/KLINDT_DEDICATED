import numpy as np
import torch


def correlation(pred: torch.Tensor, target: torch.Tensor,
                eps: float = 1e-8) -> torch.Tensor:
    """Pearson correlation per neuron.  Returns shape [n_neurons]."""
    p = pred - pred.mean(0)
    t = target - target.mean(0)
    return (p * t).sum(0) / ((p.pow(2).sum(0) * t.pow(2).sum(0)).sqrt() + eps)


def compute_metrics(model, dataloader, device,
                    return_predictions: bool = False) -> dict:
    """Evaluate model on a DataLoader.

    Returns dict with:
      mean_correlation, correlation_per_neuron, mse,
      and optionally predictions / targets (numpy arrays).
    """
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for imgs, resp in dataloader:
            preds.append(model(imgs.to(device)).cpu())
            targets.append(resp)

    preds = torch.cat(preds)
    targets = torch.cat(targets)
    corr = correlation(preds, targets)

    result = {
        'mean_correlation':       corr.mean().item(),
        'correlation_per_neuron': corr.numpy(),
        'mse':                    (preds - targets).pow(2).mean().item(),
    }
    if return_predictions:
        result['predictions'] = preds.numpy()
        result['targets']     = targets.numpy()

    return result


def bootstrap_reliability(data: np.ndarray, n_bootstrap: int = 100) -> tuple:
    """Estimate per-neuron reliability by split-half bootstrap correlation.

    Args:
        data: [time, neurons, repetitions]
        n_bootstrap: number of bootstrap iterations.

    Returns:
        reliability [n_neurons], ci [2, n_neurons]  (2.5 % and 97.5 % CI)
    """
    n_reps = data.shape[2]
    runs = []
    rng = np.random.default_rng(0)

    for _ in range(n_bootstrap):
        idx1 = rng.choice(n_reps, n_reps // 2, replace=False)
        idx2 = np.setdiff1d(np.arange(n_reps), idx1)
        if len(idx2) == 0:
            continue
        m1 = data[:, :, idx1].mean(2)
        m2 = data[:, :, idx2].mean(2)
        corrs = [np.corrcoef(m1[:, n], m2[:, n])[0, 1] for n in range(data.shape[1])]
        runs.append(corrs)

    reliability = np.mean(runs, 0)
    ci = np.percentile(runs, [2.5, 97.5], 0)
    return reliability, ci
