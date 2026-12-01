"""Навчання моделі (завдання 1–4, 6) і збереження у формат симулятора.

    python -m student.train --data data/dataset.parquet --version C --out best.onnx
    swarm-sim check best.onnx                                   # файл відповідає формату
    swarm-sim fly --model best.onnx --teacher models/reynolds.onnx --scenarios eval.json -o best.parquet

Реалізуйте функції з TODO. export_onnx готова — вона вшиває нормалізацію в граф і ставить метадані, за якими
симулятор знає, яке спостереження подавати (A, B, C) і в якій системі модель видає дію.
Правила: спліт ТІЛЬКИ по episode_id; нормалізацію рахувати ЛИШЕ по train. Ціль навчання — мітка вчителя:
label_x, label_y, label_z (body frame; типи B, C) або label_wx, label_wy, label_wz (світова система; тип A).
Входи — ваші features_A/B/C (student/observation.py), а не колонки сенсорів запису.
Базова BC-C (завдання 5: передбачення, драбина; M₀ для DAgger): SwarmPolicy(h=64), train(..., epochs=10) з типовими
lr і batch_size нижче — та сама, що в еталоні, тож її числа можна порівнювати з методичкою й між студентами. Ширшу
чи довше навчену модель робіть окремо (ваше проєктне рішення, best.onnx).
DAgger (завдання 6): val — та сама фіксована частина епізодів датасету Рейнольдса (той самий split_by_episodes),
нові записи DAgger додаються лише в train; донавчання з попередніх ваг допустиме (вкажіть це у звіті).
Датасет, менший за batch_size, теж має навчатися (хоча б один крок на епоху).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np  # noqa: F401 — знадобиться у ваших реалізаціях (TODO)
import pandas as pd
import torch


def load_dataset(path: str | Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def split_by_episodes(df: pd.DataFrame, val_frac: float = 0.2, seed: int = 0):
    """Розбити на (train_df, val_df) так, щоб кожен episode_id потрапив лише в одну частину."""
    eps = df.episode_id.unique()                                   # усі номери польотів
    n_val = int(round(len(eps) * val_frac))                        # скільки польотів у val (400 → 80)
    val_eps = np.random.default_rng(seed).choice(eps, size=n_val, replace=False)
    is_val = df.episode_id.isin(val_eps).to_numpy()                # рядок у val, якщо його політ у val
    return df[~is_val], df[is_val]
    # raise NotImplementedError


def make_arrays(df: pd.DataFrame, version: str):
    """Входи моделі (через student/observation.py: features_A / features_B / features_C) і цілі (label_*)."""
    from student import observation as obs

    if version == "A":
        inputs = (obs.features_A(df),)                                  # (n, 63), світова система
        y = df[["label_wx", "label_wy", "label_wz"]].to_numpy(np.float32)   # ціль A - теж світова система
    elif version == "B":
        inputs = (obs.features_B(df),)                                  # (n, 63), body frame
        y = df[["label_x", "label_y", "label_z"]].to_numpy(np.float32)
    elif version == "C":
        inputs = tuple(obs.features_C(df))                              # nb (n,8,6), mask (n,8), self (n,7)
        y = df[["label_x", "label_y", "label_z"]].to_numpy(np.float32)
    else:
        raise ValueError(f"version має бути A, B або C, отримано {version!r}")
    return inputs, y


def compute_scaler(inputs, y, version: str) -> dict:
    """Статистики нормалізації по train.

    A, B: x_mean, x_std (63); C: nb_mean, nb_std (6, лише по реальних сусідах), self_mean, self_std (7);
    усі: y_mean, y_std (3). Сталі ознаки (std ≈ 0) — std = 1.
    """
    def safe_std(s):
        s = np.asarray(s, np.float64)
        return np.where(s < 1e-6, 1.0, s)          # стала ознака (std ≈ 0) → ділимо на 1, а не на 0

    sc = {}
    if version in ("A", "B"):
        x = inputs[0]
        sc["x_mean"] = x.mean(0, dtype=np.float64)
        sc["x_std"] = safe_std(x.std(0, dtype=np.float64))
    else:
        nb, mask, ss = inputs
        real = nb[mask > 0.5]                        # лише реальні сусіди (порожні слоти - нулі, їх не рахуємо)
        sc["nb_mean"] = real.mean(0, dtype=np.float64)
        sc["nb_std"] = safe_std(real.std(0, dtype=np.float64))
        sc["self_mean"] = ss.mean(0, dtype=np.float64)
        sc["self_std"] = safe_std(ss.std(0, dtype=np.float64))
    sc["y_mean"] = y.mean(0, dtype=np.float64)
    sc["y_std"] = safe_std(y.std(0, dtype=np.float64))
    return {k: v.astype(np.float32) for k, v in sc.items()}


def _normalize(inputs, scaler: dict, version: str):
    """Ті самі формули, що export_onnx вшиває в граф: A, B - (x - mean) / std; C - сусіди × маска."""
    if version in ("A", "B"):
        return ((inputs[0] - scaler["x_mean"]) / scaler["x_std"],)
    nb, mask, ss = inputs
    nb = (nb - scaler["nb_mean"]) / scaler["nb_std"] * mask[..., None]   # порожні слоти лишаються нулями
    ss = (ss - scaler["self_mean"]) / scaler["self_std"]
    return nb, mask, ss


def train(model, train_data, val_data, scaler: dict, version: str, epochs: int = 10, lr: float = 2e-3,
          batch_size: int = 1024):
    """Цикл навчання з MSE на нормалізованих діях; повертає історію train/val loss."""
    def to_tensors(data):
        inputs, y = data
        xs = [torch.as_tensor(np.ascontiguousarray(a, dtype=np.float32)) for a in _normalize(inputs, scaler, version)]
        yt = torch.as_tensor(((y - scaler["y_mean"]) / scaler["y_std"]).astype(np.float32))
        return xs, yt

    xs_tr, y_tr = to_tensors(train_data)
    xs_va, y_va = to_tensors(val_data)
    n = len(y_tr)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.MSELoss()
    history = {"train": [], "val": []}

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)                               # щоепохи перемішати рядки
        total = 0.0
        for i in range(0, n, batch_size):                      # хоча б 1 крок, навіть якщо n < batch_size
            idx = perm[i:i + batch_size]
            pred = model(*[x[idx] for x in xs_tr])             # прогноз на батчі
            loss = loss_fn(pred, y_tr[idx])                    # похибка
            opt.zero_grad()
            loss.backward()                                    # як змінити ваги, щоб похибка зменшилась
            opt.step()                                         # змінити ваги
            total += loss.item() * len(idx)
        history["train"].append(total / n)

        model.eval()
        with torch.no_grad():                                  # на val лише міряємо, не вчимо
            se = 0.0
            for i in range(0, len(y_va), 8192):
                p = model(*[x[i:i + 8192] for x in xs_va])
                se += ((p - y_va[i:i + 8192]) ** 2).sum().item()
            history["val"].append(se / y_va.numel())
        print(f"епоха {ep + 1:2d}/{epochs}: train loss {history['train'][-1]:.4f} · val MSE {history['val'][-1]:.4f}")
    return history


def export_onnx(model: torch.nn.Module, scaler: dict, version: str, path: str | Path, name: str | None = None) -> Path:
    """Зберегти модель у формат симулятора (ONNX). ГОТОВО — не змінюйте.

    Нормалізація (scaler) вшивається в граф: файл приймає сирі спостереження й видає дію в м/с. Тип A видає дію у
    світовій системі, B і C — у body frame (так їх і вчили)."""
    from simulator.modelfile import export_torch

    model.eval()
    return export_torch(model, version, "world" if version == "A" else "body", path, name, scaler=scaler)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--version", choices=["A", "B", "C"], default="C")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--out", default="best.onnx")
    a = ap.parse_args()
    # TODO: load_dataset → split_by_episodes → make_arrays → compute_scaler → модель → train → export_onnx
    raise NotImplementedError
