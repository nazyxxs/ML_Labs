"""Ознаки моделі з рядків запису симулятора (завдання 2–4). features_A готова; реалізуйте features_C і features_B.

Вхід — таблиця запису (dataset.parquet, scaling_test.parquet або ваш запис swarm-sim fly): рядок = один дрон на
одному такті. Стан дрона у світовій системі — px, py, pz, vx, vy, vz, yaw (курс ψ), ціль — goal_x, goal_y, goal_z;
решта дронів того самого такту — рядки з тим самим (episode_id, step) і іншим agent_id. Дрон, що вибув, у записі
цього такту вже не має рядка.

Колонки сенсорів у записі (nb{k}_dpx … nb{k}_dvz, nb{k}_mask, self_vx … self_dgoal) — те, що симулятор подав моделі
B / C у польоті. Для вас це ВІДПОВІДЬ, з якою звіряється перевірка ознак (стартовий ноутбук і reference.grade,
допуск 1e-3), а не вхід: під час оцінювання ваші функції отримують запис БЕЗ цих колонок. features_C має повторити
сенсори зі станів (методичка, «Сенсори і спостереження моделі»):

    neighbors_detector: для дрона i — інші дрони того самого такту; відстані ‖p_j − p_i‖; лише ближчі 15 м;
        сортування за відстанню, до 8 найближчих (слот 0 — найближчий); Δp = Rz(ψ_i)ᵀ (p_j − p_i),
        Δv = Rz(ψ_i)ᵀ (v_j − v_i) — body frame; порожні слоти — нулі з маскою 0;
    self_sensor: [Rz(ψ_i)ᵀ v_i (3), Rz(ψ_i)ᵀ (ціль − p_i) / ‖ціль − p_i‖ (3), min(‖ціль − p_i‖ / 50 м, 1) (1)].

    A (n, 63) = [p, v власні (6); p, v 9 інших дронів того самого (episode_id, step) у слотах за номером agent_id
                 без себе (54; дрон, якого в цей такт немає в записі — вибув або N < 10, — нулі); ціль (3)]
    B (n, 63) = [nb (8 × 6 підряд: сусід 0 — dpx, dpy, dpz, dvx, dvy, dvz, потім сусід 1, …), mask (8), self (7)]
    C         = nb (n, 8, 6), mask (n, 8), self_state (n, 7)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

K_MAX = 8
N_MAX_A = 10
R_NEIGHBOR = 15.0     # м — радіус сенсора neighbors_detector
GOAL_NORM = 50.0      # м — нормування відстані до цілі в self_state
PV_COLS = ["px", "py", "pz", "vx", "vy", "vz"]


def group_states(df: pd.DataFrame, n_min: int = 0):
    """Стани всіх дронів такту, розкладені за номером дрона (прийом знадобиться й для features_C).

    Повертає G (такти, слоти, 6) — [p, v] дрона agent_id у слоті agent_id (дрона, якого в цей такт немає в записі,
    — нулі), present (такти, слоти) — чи є такий дрон, grp (n,) — номер такту кожного рядка df, agent (n,) —
    agent_id кожного рядка. Тож G[grp] — стани всього рою для кожного рядка, G[grp, agent] — власний стан рядка."""
    key = df.episode_id.to_numpy(np.int64) * 100_000 + df.step.to_numpy(np.int64)
    agent = df.agent_id.to_numpy(np.int64)
    uk, grp = np.unique(key, return_inverse=True)
    n_slots = int(max(agent.max() + 1, n_min)) if len(df) else n_min
    G = np.zeros((len(uk), n_slots, 6))
    present = np.zeros((len(uk), n_slots), dtype=bool)
    G[grp, agent] = df[PV_COLS].to_numpy(np.float64)
    present[grp, agent] = True
    return G, present, grp, agent


def features_A(df: pd.DataFrame, n_max: int = N_MAX_A) -> np.ndarray:
    """Тип A (наївний, світова система). Повертає (n, 63) float32 у порядку рядків df. ГОТОВО."""
    G, present, grp, agent = group_states(df, n_max)
    G = G.astype(np.float32)
    n_slots = G.shape[1]
    out = np.zeros((len(df), 6 * n_max + 3), dtype=np.float32)
    out[:, :6] = G[grp, agent]
    for s in range(n_max - 1):
        j = np.where(s < agent, s, s + 1)                           # слот s — s-й з інших дронів за номером
        ok = j < n_slots
        out[:, 6 + 6 * s:12 + 6 * s] = np.where(ok[:, None], G[grp, np.minimum(j, n_slots - 1)], 0.0)
    out[:, -3:] = df[["goal_x", "goal_y", "goal_z"]].to_numpy(np.float32)
    return out


def _to_body(x, c, s):
    """Поворот у body frame: Rz(ψ)ᵀ x. x (..., 3); c = cos ψ, s = sin ψ - форми, що broadcast-яться з x[..., 0]."""
    return np.stack([c * x[..., 0] + s * x[..., 1], -s * x[..., 0] + c * x[..., 1], x[..., 2]], axis=-1)


def features_C(df: pd.DataFrame, chunk: int = 200_000):
    """Тип C: nb (n, 8, 6), mask (n, 8), self_state (n, 7) — float32, обчислені зі станів (не з колонок сенсорів)."""
    G, present, grp, agent = group_states(df)            # стани всього рою на кожному такті
    n, n_slots = len(df), G.shape[1]
    K = min(K_MAX, n_slots)                               # скільки слотів сусідів можна заповнити
    yaw = df["yaw"].to_numpy(np.float64)
    goal = df[["goal_x", "goal_y", "goal_z"]].to_numpy(np.float64)

    nb = np.zeros((n, K_MAX, 6), dtype=np.float32)
    mask = np.zeros((n, K_MAX), dtype=np.float32)
    self_state = np.zeros((n, 7), dtype=np.float32)

    for a in range(0, n, chunk):                          # шматками, щоб не забити пам'ять
        b = min(a + chunk, n)
        rows = np.arange(b - a)
        swarm = G[grp[a:b]]                               # (m, слоти, 6): [p, v] усіх дронів того самого такту
        own = swarm[rows, agent[a:b]]                     # (m, 6): власні [p, v]
        rel = swarm - own[:, None, :]                     # [p_j - p_i, v_j - v_i] у світовій системі

        # 1) відстані до інших дронів; себе й відсутніх - нескінченність
        dist = np.linalg.norm(rel[..., :3], axis=-1)
        ok = present[grp[a:b]].copy()
        ok[rows, agent[a:b]] = False
        dist = np.where(ok, dist, np.inf)

        # 2) сортування за відстанню (стабільне, як у сенсорі), до 8 найближчих, лише ближчі 15 м
        order = np.argsort(dist, axis=1, kind="stable")[:, :K]
        valid = np.take_along_axis(dist, order, axis=1) < R_NEIGHBOR
        sel = np.take_along_axis(rel, order[..., None], axis=1)        # (m, K, 6)

        # 3) Δp і Δv у body frame дрона i; порожні слоти - нулі з маскою 0
        c, s = np.cos(yaw[a:b])[:, None], np.sin(yaw[a:b])[:, None]
        body = np.concatenate([_to_body(sel[..., :3], c, s), _to_body(sel[..., 3:], c, s)], axis=-1)
        nb[a:b, :K] = body * valid[..., None]
        mask[a:b, :K] = valid

        # 4) self_state: власна швидкість у body, одиничний напрям на ціль у body, min(відстань / 50, 1)
        c1, s1 = np.cos(yaw[a:b]), np.sin(yaw[a:b])
        g = goal[a:b] - own[:, :3]
        gd = np.linalg.norm(g, axis=1, keepdims=True)
        g_dir = np.where(gd > 1e-9, g / np.maximum(gd, 1e-9), 0.0)
        self_state[a:b, 0:3] = _to_body(own[:, 3:], c1, s1)
        self_state[a:b, 3:6] = _to_body(g_dir, c1, s1)
        self_state[a:b, 6] = np.minimum(gd[:, 0] / GOAL_NORM, 1.0)

    return nb, mask, self_state


def features_B(df: pd.DataFrame) -> np.ndarray:
    """Тип B: плаский вектор [nb (8·6), mask (8), self_state (7)] → (n, 63) float32."""
    nb, mask, self_state = features_C(df)
    return np.concatenate([nb.reshape(len(df), -1), mask, self_state], axis=1).astype(np.float32)
