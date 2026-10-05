"""A small, explicit training loop.

Lifecycle role: fine-tunes both models. Written by hand rather than with
``Trainer`` for two reasons: the loop is short enough to read in one sitting,
and it does not move under the library's major-version changes.

Early stopping is on validation macro-F1, not loss, because the headline
metric is macro-F1 and the classes are not balanced.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from nlp.train.common import set_seed


@dataclass
class TrainConfig:
    epochs: int = 8
    batch_size: int = 16
    learning_rate: float = 3e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    patience: int = 3
    seed: int = 20251005


@dataclass
class TrainResult:
    best_score: float
    best_epoch: int
    history: list[dict[str, float]]
    seconds: float


def train_model(
    model: Any,
    train_dataset: Any,
    val_dataset: Any,
    *,
    device: str,
    config: TrainConfig,
    score_fn: Callable[[Any, Any, str], float],
    quiet: bool = False,
) -> TrainResult:
    """Fine-tune ``model``, keeping the weights that scored best on validation.

    ``score_fn(model, dataset, device)`` returns the number to maximise.
    """
    import torch
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import LambdaLR
    from torch.utils.data import DataLoader

    set_seed(config.seed)
    model.to(device)
    loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(config.seed),
    )

    decay = [p for n, p in model.named_parameters() if not n.endswith("bias")]
    no_decay = [p for n, p in model.named_parameters() if n.endswith("bias")]
    optimizer = AdamW(
        [
            {"params": decay, "weight_decay": config.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=config.learning_rate,
    )

    total_steps = max(1, len(loader) * config.epochs)
    warmup_steps = int(total_steps * config.warmup_ratio)

    def lr_at(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        remaining = total_steps - warmup_steps
        return max(0.0, (total_steps - step) / max(1, remaining))

    scheduler = LambdaLR(optimizer, lr_at)
    use_amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_score = -1.0
    best_epoch = -1
    best_state: dict[str, Any] | None = None
    history: list[dict[str, float]] = []
    started = time.perf_counter()

    for epoch in range(config.epochs):
        model.train()
        running = 0.0
        for batch in loader:
            input_ids, attention_mask, labels = (t.to(device) for t in batch)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            scaler.scale(out.loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            # With AMP the scaler skips a step whose gradients overflowed. The
            # scheduler must skip it too, or the learning-rate schedule drifts
            # ahead of the optimiser by one step for every skipped batch.
            if scaler.get_scale() >= before:
                scheduler.step()
            running += float(out.loss.detach())

        score = score_fn(model, val_dataset, device)
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": round(running / len(loader), 4),
                "val_score": round(score, 4),
            }
        )
        if not quiet:
            print(
                f"    epoch {epoch + 1}/{config.epochs}  "
                f"loss {running / len(loader):.4f}  val {score:.4f}"
                + ("  *" if score > best_score else "")
            )
        if score > best_score:
            best_score, best_epoch = score, epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif epoch + 1 - best_epoch >= config.patience:
            if not quiet:
                print(f"    early stop: no improvement for {config.patience} epochs")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return TrainResult(
        best_score=best_score,
        best_epoch=best_epoch,
        history=history,
        seconds=time.perf_counter() - started,
    )


def predict_logits(model: Any, dataset: Any, device: str, batch_size: int = 64) -> Any:
    import torch
    from torch.utils.data import DataLoader

    model.eval()
    model.to(device)
    outputs = []
    with torch.no_grad():
        for batch in DataLoader(dataset, batch_size=batch_size):
            input_ids, attention_mask = batch[0].to(device), batch[1].to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            outputs.append(logits.detach().cpu())
    return torch.cat(outputs)
