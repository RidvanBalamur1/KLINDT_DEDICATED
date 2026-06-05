import copy
import torch
import torch.nn as nn

from .metrics import correlation


def train(model, dataloaders: dict, num_epochs: int, lr: float, device,
          patience: int = 15, lr_decay: float = 0.3, scheduler_patience: int = 5) -> nn.Module:
    """Train with AdamW, ReduceLROnPlateau, and early stopping.

    Tracks validation loss for early stopping; uses validation correlation
    for the LR scheduler. Restores the best-loss checkpoint before returning.

    Args:
        model:              Untrained KlindtModel (moved to device inside).
        dataloaders:        Dict with 'train' and 'validation' keys.
        num_epochs:         Maximum training epochs.
        lr:                 Initial learning rate.
        device:             torch.device.
        patience:           Early-stopping patience in epochs.
        lr_decay:           ReduceLROnPlateau decay factor.
        scheduler_patience: Epochs before LR reduction.

    Returns:
        Model restored to the best validation-loss checkpoint.
    """
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.PoissonNLLLoss(log_input=False)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=lr_decay,
        patience=scheduler_patience, threshold=5e-4,
        min_lr=lr * lr_decay ** 3,
    )

    best_val_loss = float('inf')
    best_state = None
    no_improve = 0

    for epoch in range(num_epochs):
        # ── Train ─────────────────────────────────────────────────────────────
        model.train()
        for imgs, resp in dataloaders['train']:
            imgs, resp = imgs.to(device), resp.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), resp) + model.regularizer()
            loss.backward()
            optimizer.step()

        # ── Validate ──────────────────────────────────────────────────────────
        model.eval()
        vp, vt = [], []
        with torch.no_grad():
            for imgs, resp in dataloaders['validation']:
                vp.append(model(imgs.to(device)).cpu())
                vt.append(resp)

        vp = torch.cat(vp)
        vt = torch.cat(vt)
        val_loss = criterion(vp, vt).item()
        val_corr = correlation(vp, vt).mean().item()
        scheduler.step(val_corr)

        lr_now = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch+1}/{num_epochs}  "
              f"val_loss={val_loss:.4f}  val_corr={val_corr:.4f}  lr={lr_now:.2e}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"Restored best model (val_loss={best_val_loss:.4f})")

    return model
