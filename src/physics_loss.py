import inspect
import torch
import torch.nn.functional as F
from neuralforecast.losses.pytorch import MAE


class PhysicsConstrainedLoss(MAE):
    def __init__(self, ramp_limit_mw, lambda_ramp=0.01, lambda_cap=0.001,
                 capacity_mw=None, **mae_kwargs):
        super().__init__(**mae_kwargs)
        self.ramp_limit = ramp_limit_mw
        self.lambda_ramp = lambda_ramp
        self.lambda_cap = lambda_cap
        self.capacity = capacity_mw

    def __call__(self, y, y_hat, mask=None, y_insample=None, levels=None):
        # Штатный MAE — стабилен по определению
        sig = inspect.signature(super().__call__)
        kwargs = {"y": y, "y_hat": y_hat, "mask": mask, "y_insample": y_insample}
        if "levels" in sig.parameters:
            kwargs["levels"] = levels
        loss_data = super().__call__(**kwargs)

        # Приводим y_hat к форме y
        if y_hat.dim() > y.dim():
            y_hat = y_hat.squeeze(-1)

        # Ramp-штраф: Huber вместо квадрата (устойчив к выбросам)
        diff = y_hat[:, 1:] - y_hat[:, :-1]
        exceed = torch.clamp(torch.abs(diff) - self.ramp_limit, min=0.0)
        loss_ramp = F.smooth_l1_loss(
            exceed, torch.zeros_like(exceed), reduction="mean"
        )

        # Capacity / non-negativity: тот же Huber
        loss_cap = F.smooth_l1_loss(
            torch.clamp(-y_hat, min=0.0),
            torch.zeros_like(y_hat),
            reduction="mean",
        )
        if self.capacity is not None:
            loss_cap = loss_cap + F.smooth_l1_loss(
                torch.clamp(y_hat - self.capacity, min=0.0),
                torch.zeros_like(y_hat),
                reduction="mean",
            )



        return loss_data + self.lambda_ramp * loss_ramp + self.lambda_cap * loss_cap


class PhysicsConstrainedLossNorm(MAE):
    def __init__(self, ramp_limit_mw, lambda_ramp=0.1, lambda_cap=0.05,
                 capacity_mw=None, scale_mw=None, **mae_kwargs):
        super().__init__(**mae_kwargs)
        self.ramp_limit = float(ramp_limit_mw)
        self.lambda_ramp = float(lambda_ramp)
        self.lambda_cap = float(lambda_cap)
        self.capacity = float(capacity_mw) if capacity_mw is not None else None
        # Масштаб для приведения штрафов к порядку MAE (например, std или IQR ряда)
        self.scale = float(scale_mw) if scale_mw is not None else max(self.ramp_limit, 1.0)

    def __call__(self, y, y_hat, mask=None, y_insample=None, levels=None):
        sig = inspect.signature(super().__call__)
        kwargs = {"y": y, "y_hat": y_hat, "mask": mask, "y_insample": y_insample}
        if "levels" in sig.parameters:
            kwargs["levels"] = levels
        loss_data = super().__call__(**kwargs)

        if y_hat.dim() > y.dim():
            y_hat = y_hat.squeeze(-1)

        # 1. Ramp-штраф в МВт (без деления ramp_limit на std снаружи!)
        diff = y_hat[:, 1:] - y_hat[:, :-1]
        exceed = torch.clamp(torch.abs(diff) - self.ramp_limit, min=0.0)
        # beta = 0.1 * ramp_limit делает переход Huber плавным в масштабе МВт
        beta_ramp = max(0.1 * self.ramp_limit, 1.0)
        loss_ramp = F.smooth_l1_loss(
            exceed, torch.zeros_like(exceed), beta=beta_ramp, reduction="none"
        )
        if mask is not None:
            pair_mask = mask[:, 1:] * mask[:, :-1]
            loss_ramp = (loss_ramp * pair_mask).sum() / pair_mask.sum().clamp_min(1.0)
        else:
            loss_ramp = loss_ramp.mean()

        # 2. Capacity / non-negativity
        loss_cap = F.smooth_l1_loss(
            torch.clamp(-y_hat, min=0.0),
            torch.zeros_like(y_hat),
            beta=beta_ramp,
            reduction="none",
        )
        if self.capacity is not None:
            loss_cap = loss_cap + F.smooth_l1_loss(
                torch.clamp(y_hat - self.capacity, min=0.0),
                torch.zeros_like(y_hat),
                beta=beta_ramp,
                reduction="none",
            )
        if mask is not None:
            loss_cap = (loss_cap * mask).sum() / mask.sum().clamp_min(1.0)
        else:
            loss_cap = loss_cap.mean()

        return loss_data + self.lambda_ramp * loss_ramp + self.lambda_cap * loss_cap


class HybridCSMPhysicsLoss(MAE):
    """
    Гибридный лосс для прогноза электропотребления и попадания в ЧСМ:
      1. MAE (базовый уровень в МВт)
      2. Peak-asymmetry (защита от срезания пиков)
      3. Window Softmax-KL (точность ранжирования топ-1 / топ-2 часов в окнах)
      4. Physics Ramp & Capacity (гладкость и физические границы)
    """
    def __init__(
        self,
        ramp_limit_mw: float,
        capacity_mw: float = None,
        scale_mw: float = 100.0,
        lambda_ramp: float = 0.03,
        lambda_cap: float = 0.02,
        lambda_rank: float = 0.25,
        lambda_peak: float = 0.15,
        tau_mw: float = 35.0,
        win_len: int = 6,
        **mae_kwargs,
    ):
        super().__init__(**mae_kwargs)
        self.ramp_limit = float(ramp_limit_mw)
        self.capacity = float(capacity_mw) if capacity_mw is not None else None
        self.scale_mw = float(scale_mw)  # ~1 MAE или std разницы внутри окна (в МВт)
        self.lambda_ramp = float(lambda_ramp)
        self.lambda_cap = float(lambda_cap)
        self.lambda_rank = float(lambda_rank)
        self.lambda_peak = float(lambda_peak)
        self.tau_mw = float(tau_mw)      # температура softmax в МВт (меньше -> жестче топ-1)
        self.win_len = int(win_len)      # длина окна ЧСМ (6 часов покрывает [4..7] и [11..16])

    def _masked_mean(self, val, mask):
        if mask is None:
            return val.mean()
        return (val * mask).sum() / mask.sum().clamp_min(1.0)

    def __call__(self, y, y_hat, mask=None, y_insample=None, levels=None):
        sig = inspect.signature(super().__call__)
        kwargs = {"y": y, "y_hat": y_hat, "mask": mask, "y_insample": y_insample}
        if "levels" in sig.parameters:
            kwargs["levels"] = levels
        loss_mae = super().__call__(**kwargs)

        if y_hat.dim() > y.dim():
            y_hat = y_hat.squeeze(-1)

        # ── 1. Асимметричный штраф за срезание суточных пиков ──────────────
        # Находим верхние 25% часов в каждом примере батча (потенциальные часы ЧСМ)
        q75 = torch.quantile(y, 0.75, dim=1, keepdim=True)
        is_high = (y >= q75).float()
        under_pred = torch.clamp(y - y_hat, min=0.0)  # модель занизила пик
        loss_peak = self._masked_mean(under_pred * is_high, mask)

        # ── 2. Ранжирование топ-1 / топ-2 внутри скользящих окон (форма ЧСМ) ─
        # Нарезаем горизонт H=48 на перекрывающиеся окна длиной win_len (6 часов)
        if y.size(1) >= self.win_len:
            y_win = y.unfold(dimension=1, size=self.win_len, step=1)          # [B, N_win, W]
            yh_win = y_hat.unfold(dimension=1, size=self.win_len, step=1)     # [B, N_win, W]

            # Центрируем внутри каждого окна, чтобы убрать влияние общего смещения
            y_c = y_win - y_win.mean(dim=-1, keepdim=True)
            yh_c = yh_win - yh_win.mean(dim=-1, keepdim=True)

            # Распределение вероятностей максимума внутри окна
            p_true = F.softmax(y_c / self.tau_mw, dim=-1)
            log_p_pred = F.log_softmax(yh_c / self.tau_mw, dim=-1)

            # KL(p_true || p_pred) в натах, умножаем на scale_mw, чтобы порядок совпадал с MAE
            kl = (p_true * (torch.log(p_true.clamp_min(1e-8)) - log_p_pred)).sum(dim=-1)
            if mask is not None:
                w_mask = mask.unfold(dimension=1, size=self.win_len, step=1).min(dim=-1).values
                loss_rank = self._masked_mean(kl, w_mask) * self.scale_mw
            else:
                loss_rank = kl.mean() * self.scale_mw
        else:
            loss_rank = torch.tensor(0.0, device=y.device)

        # ── 3. Физический штраф за превышение рампа ─────────────────────────
        diff = y_hat[:, 1:] - y_hat[:, :-1]
        exceed = torch.clamp(torch.abs(diff) - self.ramp_limit, min=0.0)
        beta_ramp = max(0.1 * self.ramp_limit, 1.0)
        ramp_err = F.smooth_l1_loss(exceed, torch.zeros_like(exceed), beta=beta_ramp, reduction="none")
        pair_mask = (mask[:, 1:] * mask[:, :-1]) if mask is not None else None
        loss_ramp = self._masked_mean(ramp_err, pair_mask)

        # ── 4. Физические границы мощности ─────────────────────────────────
        cap_err = F.smooth_l1_loss(
            torch.clamp(-y_hat, min=0.0), torch.zeros_like(y_hat), beta=beta_ramp, reduction="none"
        )
        if self.capacity is not None:
            cap_err = cap_err + F.smooth_l1_loss(
                torch.clamp(y_hat - self.capacity, min=0.0),
                torch.zeros_like(y_hat),
                beta=beta_ramp,
                reduction="none",
            )
        loss_cap = self._masked_mean(cap_err, mask)

        return (
            loss_mae
            + self.lambda_peak * loss_peak
            + self.lambda_rank * loss_rank
            + self.lambda_ramp * loss_ramp
            + self.lambda_cap * loss_cap
        )

class PeakFocusedCSMLoss(MAE):
    """
    Улучшенный физический лосс под ЧСМ:
      1. MAE (базовый уровень в МВт)
      2. Сбалансированный фокус на пиках (взвешенный L1 на верхних 25% часов без сдвига bias)
      3. Взвешенный Window Softmax-KL: ранжирование применяется ТОЛЬКО к горбам нагрузки
         (окна выше медианы суток и с выраженным пиком), с более острой температурой tau_mw
      4. Physics Ramp & Capacity (гладкость и границы)
    """
    def __init__(
        self,
        ramp_limit_mw: float,
        capacity_mw: float = None,
        scale_mw: float = 100.0,
        lambda_ramp: float = 0.03,
        lambda_cap: float = 0.01,
        lambda_rank: float = 0.45,
        lambda_peak: float = 0.25,
        tau_mw: float = 20.0,
        win_len: int = 6,
        **mae_kwargs,
    ):
        super().__init__(**mae_kwargs)
        self.ramp_limit = float(ramp_limit_mw)
        self.capacity = float(capacity_mw) if capacity_mw is not None else None
        self.scale_mw = float(scale_mw)
        self.lambda_ramp = float(lambda_ramp)
        self.lambda_cap = float(lambda_cap)
        self.lambda_rank = float(lambda_rank)
        self.lambda_peak = float(lambda_peak)
        self.tau_mw = float(tau_mw)
        self.win_len = int(win_len)

    def _masked_mean(self, val, mask):
        if mask is None:
            return val.mean()
        return (val * mask).sum() / mask.sum().clamp_min(1.0)

    def __call__(self, y, y_hat, mask=None, y_insample=None, levels=None):
        sig = inspect.signature(super().__call__)
        kwargs = {"y": y, "y_hat": y_hat, "mask": mask, "y_insample": y_insample}
        if "levels" in sig.parameters:
            kwargs["levels"] = levels
        loss_mae = super().__call__(**kwargs)

        if y_hat.dim() > y.dim():
            y_hat = y_hat.squeeze(-1)

        # ── 1. Симметричный фокус на часах пиковой зоны (верхние 25% суток) ──
        # Вместо одностороннего clamp(y - y_hat) используем |y - y_hat| с легкой
        # асимметрией 1.2 : 0.8 — это держит форму пика острой и не задирает bias_MW
        q75 = torch.quantile(y, 0.75, dim=1, keepdim=True)
        is_high = (y >= q75).float()
        err = y - y_hat
        asym_abs = torch.where(err >= 0, 1.2 * err, -0.8 * err)
        loss_peak = self._masked_mean(asym_abs * is_high, mask)

        # ── 2. Ранжирование топ-1 / топ-2 ТОЛЬКО в пиковых окнах (горбах ЧСМ) ─
        if y.size(1) >= self.win_len:
            y_win = y.unfold(dimension=1, size=self.win_len, step=1)       # [B, N_win, W]
            yh_win = y_hat.unfold(dimension=1, size=self.win_len, step=1)  # [B, N_win, W]

            # Маска пиковых окон: максимум окна должен быть выше 60-го перцентиля
            # всего горизонта H=48 (отсекаем ночные провалы 00:00-06:00!)
            q60_horizon = torch.quantile(y, 0.60, dim=1, keepdim=True)     # [B, 1]
            win_max = y_win.max(dim=-1).values                             # [B, N_win]
            peak_win_weight = (win_max >= q60_horizon).float()             # [B, N_win]

            # Дополнительно взвешиваем окно по его размаху (std): плоские окна не шумят
            win_std = y_win.std(dim=-1)
            peak_win_weight = peak_win_weight * (win_std / (win_std.mean(dim=-1, keepdim=True) + 1e-6)).clamp(0.2, 2.0)

            y_c = y_win - y_win.mean(dim=-1, keepdim=True)
            yh_c = yh_win - yh_win.mean(dim=-1, keepdim=True)

            p_true = F.softmax(y_c / self.tau_mw, dim=-1)
            log_p_pred = F.log_softmax(yh_c / self.tau_mw, dim=-1)

            kl = (p_true * (torch.log(p_true.clamp_min(1e-8)) - log_p_pred)).sum(dim=-1)

            w_mask = peak_win_weight
            if mask is not None:
                valid_w = mask.unfold(dimension=1, size=self.win_len, step=1).min(dim=-1).values
                w_mask = w_mask * valid_w

            loss_rank = self._masked_mean(kl, w_mask) * self.scale_mw
        else:
            loss_rank = torch.tensor(0.0, device=y.device)

        # ── 3. Физический штраф за превышение рампа ─────────────────────────
        diff = y_hat[:, 1:] - y_hat[:, :-1]
        exceed = torch.clamp(torch.abs(diff) - self.ramp_limit, min=0.0)
        beta_ramp = max(0.1 * self.ramp_limit, 1.0)
        ramp_err = F.smooth_l1_loss(exceed, torch.zeros_like(exceed), beta=beta_ramp, reduction="none")
        pair_mask = (mask[:, 1:] * mask[:, :-1]) if mask is not None else None
        loss_ramp = self._masked_mean(ramp_err, pair_mask)

        # ── 4. Физические границы мощности ─────────────────────────────────
        cap_err = F.smooth_l1_loss(
            torch.clamp(-y_hat, min=0.0), torch.zeros_like(y_hat), beta=beta_ramp, reduction="none"
        )
        if self.capacity is not None:
            cap_err = cap_err + F.smooth_l1_loss(
                torch.clamp(y_hat - self.capacity, min=0.0),
                torch.zeros_like(y_hat),
                beta=beta_ramp,
                reduction="none",
            )
        loss_cap = self._masked_mean(cap_err, mask)

        return (
            loss_mae
            + self.lambda_peak * loss_peak
            + self.lambda_rank * loss_rank
            + self.lambda_ramp * loss_ramp
            + self.lambda_cap * loss_cap
        )

class AsymmetricHybridCSMPhysicsLoss(HybridCSMPhysicsLoss):
    """
    Наследник HybridCSMPhysicsLoss с добавленным глобальным
    асимметричным MAE (LinLin-style):

        asym = alpha_under * max(y - ŷ, 0) + alpha_over * max(ŷ - y, 0)

    Применяется на ВСЕХ часах (а не только top-25%, как loss_peak родителя).
    Идея: недооценка пика приводит к дорогим закупкам на BR, поэтому
    штраф за неё выше. lambda_asym управляет вкладом относительно
    остальных компонент (MAE + peak + rank + ramp + cap).
    """

    def __init__(
        self,
        *,
        lambda_asym: float = 0.2,
        alpha_under: float = 2.0,
        alpha_over: float = 1.0,
        **parent_kwargs,
    ):
        super().__init__(**parent_kwargs)
        self.lambda_asym = float(lambda_asym)
        self.alpha_under = float(alpha_under)
        self.alpha_over = float(alpha_over)
        if self.alpha_under < self.alpha_over:
            raise ValueError(
                f"alpha_under ({self.alpha_under}) должен быть >= "
                f"alpha_over ({self.alpha_over}): недооценка должна "
                f"штрафоваться сильнее переоценки"
            )

    def __call__(self, y, y_hat, mask=None, y_insample=None, levels=None):
        base = super().__call__(
            y, y_hat, mask=mask, y_insample=y_insample, levels=levels
        )

        if y_hat.dim() > y.dim():
            y_hat = y_hat.squeeze(-1)

        err = y - y_hat
        asym = torch.where(
            err > 0,
            self.alpha_under * err,       # недооценка — тяжелее
            self.alpha_over * (-err),     # переоценка — легче
        )
        loss_asym = self._masked_mean(asym, mask)

        return base + self.lambda_asym * loss_asym