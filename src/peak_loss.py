# src/peak_loss.py
import inspect

import torch
import torch.nn.functional as F
from neuralforecast.losses.pytorch import MAE


class PeakAwareLoss(MAE):
    def __init__(self, lambda_shape=0.5, lambda_peak=0.2, lags=(1, 2, 3, 6),
                 seg=24, tau=0.25, **kw):
        super().__init__(**kw)
        self.lambda_shape, self.lambda_peak = lambda_shape, lambda_peak
        self.lags, self.seg, self.tau = lags, seg, tau

    def __call__(self, y, y_hat, mask=None, y_insample=None, **kw):
        sig = inspect.signature(super().__call__).parameters
        args = {"y": y, "y_hat": y_hat, "mask": mask}
        if "y_insample" in sig:
            args["y_insample"] = y_insample
        loss = super().__call__(**args)

        # Сжимаем y_hat и y НЕЗАВИСИМО друг от друга
        if y_hat.dim() > 2:
            y_hat = y_hat.squeeze(-1)
        if y.dim() > 2:
            y = y.squeeze(-1)

        if y_hat.shape != y.shape:
            raise ValueError(
                f"PeakAwareLoss: формы не совпадают. "
                f"y_hat={tuple(y_hat.shape)}, y={tuple(y.shape)}"
            )

        # форма: разности на нескольких лагах
        shape = sum(
            ((y_hat[:, L:] - y_hat[:, :-L]) - (y[:, L:] - y[:, :-L])).abs().mean()
            for L in self.lags
        ) / len(self.lags)

        # мягкий пик в каждом 24-часовом отрезке горизонта
        n = (y.shape[1] // self.seg) * self.seg
        yh = y_hat[:, :n].reshape(-1, self.seg)
        yt = y[:, :n].reshape(-1, self.seg)
        z = lambda a: (a - a.mean(1, keepdim=True)) / (a.std(1, keepdim=True) + 1e-6)
        q = F.softmax(z(yt) / self.tau, dim=1)
        logp = F.log_softmax(z(yh) / self.tau, dim=1)
        peak = -(q * logp).sum(1).mean()

        return loss + self.lambda_shape * shape + self.lambda_peak * peak