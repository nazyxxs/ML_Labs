"""Архітектури нейромереж (завдання 2–4). Реалізуйте класи нижче.

Модель здається файлом ONNX (student/train.py: export_onnx), тож архітектура може бути будь-якою — симулятор
бачить лише граф. Перша модель (поліноміальна регресія) — у стартовому ноутбуці, на scikit-learn.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MLPPolicy(nn.Module):
    """MLP для типів A і B: 2–3 приховані шари по 64–128 нейронів, ReLU, вихід — 3 (v_cmd)."""

    def __init__(self, input_dim: int, hidden: int = 128, n_layers: int = 3):
        super().__init__()
        layers = []
        d = input_dim                                   # скільки чисел приходить у шар (спершу 63)
        for _ in range(n_layers):                       # n_layers прихованих шарів
            layers += [nn.Linear(d, hidden), nn.ReLU()] # шар: зважена сума → ReLU (від'ємне → 0)
            d = hidden                                  # наступний шар отримує hidden чисел
        layers.append(nn.Linear(d, 3))                  # вихідний шар: 3 числа - команда швидкості
        self.net = nn.Sequential(*layers)               # з'єднати всі шари по черзі

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)                              # x (батч, 63) → (батч, 3)

class SwarmPolicy(nn.Module):
    """Deep Sets для типу C (завдання 4).

    φ — спільна мережа для кожного сусіда; маска множиться ДО агрегації; агрегація — середнє (або сума)
    по сусідах; ρ(z, self_state) → дія (3).
    nb (B, K, 6), mask (B, K), self_state (B, 7) → (B, 3)
    """

    def __init__(self, d_nb: int = 6, d_self: int = 7, h: int = 64):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(d_nb, h), nn.ReLU(),          # φ: один сусід (6) → h чисел
                                 nn.Linear(h, h), nn.ReLU())
        self.rho = nn.Sequential(nn.Linear(h + d_self, h), nn.ReLU(),    # ρ: [середнє по сусідах (h), self (7)] → 3
                                 nn.Linear(h, 3))

    def forward(self, nb, mask, self_state):
        # nb (M, 8, 6), mask (M, 8), self_state (M, 7); M - кількість дронів у батчі
        h = self.phi(nb) * mask.unsqueeze(-1)                         # φ для кожного сусіда; порожні слоти → 0 (маска ДО агрегації)
        z = h.sum(1) / mask.sum(1, keepdim=True).clamp(min=1)         # середнє по справжніх сусідах (0 сусідів → ділимо на 1)
        return self.rho(torch.cat([z, self_state], -1))               # ρ(z, self_state) → команда (3)
    
# Для проектного рішення
class SwarmPolicyMeanSum(nn.Module):
    """Моє проєктне рішення: Deep Sets з агрегацією «середнє + сума».

    У Рейнольдса відштовхування - сума по сусідах (росте з їх кількістю), а вирівнювання і згуртованість - середні.
    Лише середнє не зберігає кількість сусідів, тому ρ отримує обидва: [mean φ, sum φ / K, self_state].
    Входи ті самі, що в SwarmPolicy: nb (M, 8, 6), mask (M, 8), self_state (M, 7) → (M, 3).
    """

    def __init__(self, d_nb: int = 6, d_self: int = 7, h: int = 64, k_max: int = 8):
        super().__init__()
        self.k_max = k_max
        self.phi = nn.Sequential(nn.Linear(d_nb, h), nn.ReLU(),
                                 nn.Linear(h, h), nn.ReLU())
        self.rho = nn.Sequential(nn.Linear(2 * h + d_self, h), nn.ReLU(),   # вхід ρ: середнє (h) + сума (h) + self (7)
                                 nn.Linear(h, 3))

    def forward(self, nb, mask, self_state):
        h = self.phi(nb) * mask.unsqueeze(-1)                         # маска ДО агрегації
        s = h.sum(1)                                                  # сума по справжніх сусідах
        z_mean = s / mask.sum(1, keepdim=True).clamp(min=1)          # середнє (як у базовій C)
        z_sum = s / self.k_max                                        # сума, поділена на 8 - зберігає кількість
        return self.rho(torch.cat([z_mean, z_sum, self_state], -1))