from __future__ import annotations
import argparse
import math
import os
from tqdm import tqdm
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Patch
from scipy.integrate import cumulative_trapezoid, solve_ivp
import matplotlib
os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "matplotlib-codex"))
matplotlib.use('MacOSX')
ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "fig"
MOVIE_DIR = ROOT / "movie"


@dataclass(frozen=False)
class Params:
    m: float = 37.8e-3
    m_h: float = 1892.3e-3
    I_c: float = 0.036
    a: float = 20e-3
    g: float = 9.8
    alpha: float = math.pi / 4.0
    phi: float = math.radians(1.25)
    L_0: float = 237e-3
    k: float = 2700.0
    c: float = 10.0
    F_0: float = 0.0


P = Params()


def dynamics_mat(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m, m_h, I_c, a, g = P.m, P.m_h, P.I_c, P.a, P.g
    alpha, phi, L_0, k, c, F_0 = P.alpha, P.phi, P.L_0, P.k, P.c, P.F_0
    theta, L_1, L_2 = q[2], q[3], q[4]
    dtheta, dL_1, dL_2 = q[7], q[8], q[9]

    M = np.array(
        [
            [
                8 * m + m_h,
                0,
                L_1 * m * np.cos(4 * alpha + theta)
                - L_0 * m * np.cos(4 * alpha + theta)
                + L_0 * m * np.cos(alpha + theta)
                - L_2 * m * np.cos(alpha + theta)
                + 8 * L_1 * m * np.cos(theta)
                + L_1 * m_h * np.cos(theta),
                8 * m * np.sin(theta)
                + m_h * np.sin(theta)
                + m * np.sin(4 * alpha + theta),
                -m * np.sin(alpha + theta),
            ],
            [
                0,
                8 * m + m_h,
                L_0 * m * np.sin(4 * alpha + theta)
                - L_1 * m_h * np.sin(theta)
                - 8 * L_1 * m * np.sin(theta)
                - L_1 * m * np.sin(4 * alpha + theta)
                - L_0 * m * np.sin(alpha + theta)
                + L_2 * m * np.sin(alpha + theta),
                8 * m * np.cos(theta)
                + m_h * np.cos(theta)
                + m * np.cos(4 * alpha + theta),
                -m * np.cos(alpha + theta),
            ],
            [
                L_1 * m * np.cos(4 * alpha + theta)
                - L_0 * m * np.cos(4 * alpha + theta)
                + L_0 * m * np.cos(alpha + theta)
                - L_2 * m * np.cos(alpha + theta)
                + 8 * L_1 * m * np.cos(theta)
                + L_1 * m_h * np.cos(theta),
                L_0 * m * np.sin(4 * alpha + theta)
                - L_1 * m_h * np.sin(theta)
                - 8 * L_1 * m * np.sin(theta)
                - L_1 * m * np.sin(4 * alpha + theta)
                - L_0 * m * np.sin(alpha + theta)
                + L_2 * m * np.sin(alpha + theta),
                I_c
                + 6 * L_0 ** 2 * m
                + 9 * L_1 ** 2 * m
                + L_2 ** 2 * m
                + L_1 ** 2 * m_h
                + 8 * a ** 2 * m
                - 12 * L_0 * a * m
                - 2 * L_1 * a * m
                - 2 * L_2 * a * m
                + 2 * L_1 ** 2 * m * np.cos(4 * alpha)
                + 2 * L_0 * L_1 * m * np.cos(alpha)
                - 2 * L_1 * L_2 * m * np.cos(alpha)
                - 2 * L_0 * L_1 * m * np.cos(4 * alpha),
                m
                * (
                        L_2 * np.sin(alpha)
                        - L_0 * np.sin(alpha)
                        + L_0 * np.sin(4 * alpha)
                ),
                -L_1 * m * np.sin(alpha),
            ],
            [
                8 * m * np.sin(theta)
                + m_h * np.sin(theta)
                + m * np.sin(4 * alpha + theta),
                8 * m * np.cos(theta)
                + m_h * np.cos(theta)
                + m * np.cos(4 * alpha + theta),
                m
                * (
                        L_2 * np.sin(alpha)
                        - L_0 * np.sin(alpha)
                        + L_0 * np.sin(4 * alpha)
                ),
                9 * m + m_h + 2 * m * np.cos(4 * alpha),
                -m * np.cos(alpha),
            ],
            [
                -m * np.sin(alpha + theta),
                -m * np.cos(alpha + theta),
                -L_1 * m * np.sin(alpha),
                -m * np.cos(alpha),
                m,
            ],
        ],
        dtype=float,
    )

    B = np.array(
        [
            16 * dL_1 * dtheta * m * np.cos(theta)
            - 2 * dL_2 * dtheta * m * np.cos(alpha + theta)
            + 2 * dL_1 * dtheta * m_h * np.cos(theta)
            - L_0 * dtheta ** 2 * m * np.sin(alpha + theta)
            + L_2 * dtheta ** 2 * m * np.sin(alpha + theta)
            + 2 * dL_1 * dtheta * m * np.cos(4 * alpha + theta)
            - 8 * L_1 * dtheta ** 2 * m * np.sin(theta)
            - L_1 * dtheta ** 2 * m_h * np.sin(theta)
            + L_0 * dtheta ** 2 * m * np.sin(4 * alpha + theta)
            - L_1 * dtheta ** 2 * m * np.sin(4 * alpha + theta),
            2 * dL_2 * dtheta * m * np.sin(alpha + theta)
            - L_0 * dtheta ** 2 * m * np.cos(alpha + theta)
            + L_2 * dtheta ** 2 * m * np.cos(alpha + theta)
            - 16 * dL_1 * dtheta * m * np.sin(theta)
            - 2 * dL_1 * dtheta * m_h * np.sin(theta)
            - 2 * dL_1 * dtheta * m * np.sin(4 * alpha + theta)
            - 8 * L_1 * dtheta ** 2 * m * np.cos(theta)
            - L_1 * dtheta ** 2 * m_h * np.cos(theta)
            + L_0 * dtheta ** 2 * m * np.cos(4 * alpha + theta)
            - L_1 * dtheta ** 2 * m * np.cos(4 * alpha + theta),
            2
            * dtheta
            * (
                    9 * L_1 * dL_1 * m
                    + L_2 * dL_2 * m
                    + L_1 * dL_1 * m_h
                    - a * dL_1 * m
                    - a * dL_2 * m
                    + L_0 * dL_1 * m * np.cos(alpha)
                    - L_1 * dL_2 * m * np.cos(alpha)
                    - L_2 * dL_1 * m * np.cos(alpha)
                    - L_0 * dL_1 * m * np.cos(4 * alpha)
                    + 2 * L_1 * dL_1 * m * np.cos(4 * alpha)
            ),
            c * dL_1
            - 9 * L_1 * dtheta ** 2 * m
            - L_1 * dtheta ** 2 * m_h
            + a * dtheta ** 2 * m
            + L_0 * dtheta ** 2 * m * np.cos(4 * alpha)
            - 2 * L_1 * dtheta ** 2 * m * np.cos(4 * alpha)
            + 2 * dL_2 * dtheta * m * np.sin(alpha)
            - L_0 * dtheta ** 2 * m * np.cos(alpha)
            + L_2 * dtheta ** 2 * m * np.cos(alpha),
            c * dL_2
            - dtheta
            * m
            * (
                    L_2 * dtheta
                    - a * dtheta
                    + 2 * dL_1 * np.sin(alpha)
                    - L_1 * dtheta * np.cos(alpha)
            ),
        ],
        dtype=float,
    )

    G = np.array(
        [
            -g * np.sin(phi) * (8 * m + m_h),
            g * np.cos(phi) * (8 * m + m_h),
            L_2 * g * m * np.sin(alpha + phi + theta)
            - L_1 * g * m_h * np.sin(phi + theta)
            - L_0 * g * m * np.sin(alpha + phi + theta)
            - 8 * L_1 * g * m * np.sin(phi + theta)
            + L_0 * g * m * np.sin(4 * alpha + phi + theta)
            - L_1 * g * m * np.sin(4 * alpha + phi + theta),
            L_1 * k
            - L_0 * k
            - F_0
            + g * m * np.cos(4 * alpha + phi + theta)
            + 8 * g * m * np.cos(phi + theta)
            + g * m_h * np.cos(phi + theta),
            -F_0 - (k * (2 * L_0 - 2 * L_2)) / 2 - g * m * np.cos(alpha + phi + theta),
        ],
        dtype=float,
    )
    return M, B + G


def constrained_rhs(q: np.ndarray, J: np.ndarray, dJ: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    M, h = dynamics_mat(q)
    Minv_h = np.linalg.solve(M, h)
    Minv_Jt = np.linalg.solve(M, J.T)
    if dJ is None:
        rhs = J @ Minv_h
    else:
        rhs = J @ Minv_h - dJ @ q[5:10]
    lam = np.linalg.solve(J @ Minv_Jt, rhs)
    dq = np.zeros(10)
    dq[:5] = q[5:10]
    dq[5:10] = np.linalg.solve(M, J.T @ lam - h)
    return dq, lam


def rimless_single(_t: float, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    J = np.array([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0]], dtype=float)
    return constrained_rhs(q, J)


def rimless_clutch(_t: float, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    J = np.array([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 1, 0]], dtype=float)
    return constrained_rhs(q, J)


def rimless_double(_t: float, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    alpha = P.alpha
    J33 = q[3] * np.cos(q[2]) - q[4] * np.cos(alpha + q[2])
    J35 = -np.sin(q[2] + alpha)
    J43 = -q[3] * np.sin(q[2]) + q[4] * np.sin(alpha + q[2])
    J45 = -np.cos(q[2] + alpha)

    dJ33 = (
            q[8] * np.cos(q[2])
            - q[3] * np.sin(q[2]) * q[7]
            - q[9] * np.cos(alpha + q[2])
            + q[4] * np.sin(alpha + q[2]) * q[7]
    )
    dJ35 = -np.cos(q[2] + alpha) * q[7]
    dJ43 = (
            -q[8] * np.sin(q[2])
            - q[3] * np.cos(q[2]) * q[7]
            + q[9] * np.sin(alpha + q[2])
            + q[4] * np.cos(alpha + q[2]) * q[7]
    )
    dJ45 = np.sin(q[2] + alpha) * q[7]

    J = np.array(
        [
            [1, 0, 0, 0, 0],
            [0, 1, 0, 0, 0],
            [1, 0, J33, np.sin(q[2]), J35],
            [0, 1, J43, np.cos(q[2]), J45],
        ],
        dtype=float,
    )
    dJ = np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, dJ33, np.cos(q[2]) * q[7], dJ35],
            [0, 0, dJ43, -np.sin(q[2]) * q[7], dJ45],
        ],
        dtype=float,
    )
    return constrained_rhs(q, J, dJ)


def rhs_for_phase(phase: int):
    funcs = {1: rimless_single, 2: rimless_clutch, 3: rimless_double}

    def rhs(t: float, q: np.ndarray) -> np.ndarray:
        return funcs[phase](t, q)[0]

    return rhs


def clutch_dl1(_t: float, q: np.ndarray) -> float:
    return q[8]


def detect_collision(_t: float, q: np.ndarray) -> np.ndarray:
    alpha, phi, L_0 = P.alpha, P.phi, P.L_0
    x = q[3] * np.sin(q[2]) + L_0 * np.sin(alpha - q[2])
    z = q[3] * np.cos(q[2]) - L_0 * np.cos(alpha - q[2])
    Z = z * np.cos(phi) - x * np.sin(phi)
    Z1 = -np.sqrt(L_0 ** 2 + q[3] ** 2 - 2 * L_0 * q[3] * np.cos(alpha)) * np.sin(phi)

    xl = q[3] * np.sin(q[2]) - L_0 * np.sin(alpha + q[2])
    zl = q[3] * np.cos(q[2]) - L_0 * np.cos(alpha + q[2])
    Zl = zl * np.cos(phi) - xl * np.sin(phi)
    Z1l = np.sqrt(L_0 ** 2 + q[3] ** 2 - 2 * L_0 * q[3] * np.cos(alpha)) * np.sin(phi)
    return np.array([Z - Z1, Zl - Z1l])


def end_double_event(_t: float, q: np.ndarray) -> float:
    return rimless_double(_t, q)[1][3]


def change_leg_clutch(q: np.ndarray) -> np.ndarray:
    q0 = np.array(q, dtype=float)
    q0[5] = 0.0
    q0[6] = 0.0
    q0[8] = 0.0
    return q0


def change_leg(q: np.ndarray) -> np.ndarray:
    alpha, L_0 = P.alpha, P.L_0
    qm = np.zeros(10)
    qm[0] = q[0] + q[3] * np.sin(q[2]) + L_0 * np.sin(alpha - q[2])
    qm[1] = q[1] + q[3] * np.cos(q[2]) - L_0 * np.cos(alpha - q[2])
    qm[2] = q[2] - alpha
    qm[3] = L_0
    qm[4] = q[3]
    qm[5] = q[5] + (q[3] * np.cos(q[2]) - L_0 * np.cos(alpha - q[2])) * q[7] + q[8] * np.sin(q[2])
    qm[6] = q[6] - (q[3] * np.sin(q[2]) + L_0 * np.sin(alpha - q[2])) * q[7] + q[8] * np.cos(q[2])
    qm[7] = q[7]
    qm[8] = 0.0
    qm[9] = q[8]

    M, _ = dynamics_mat(qm)
    J33 = qm[3] * np.cos(qm[2]) - qm[4] * np.cos(alpha + qm[2])
    J35 = -np.sin(qm[2] + alpha)
    J43 = -qm[3] * np.sin(qm[2]) + qm[4] * np.sin(alpha + qm[2])
    J45 = -np.cos(qm[2] + alpha)
    Ji = np.array(
        [
            [1, 0, 0, 0, 0],
            [0, 1, 0, 0, 0],
            [1, 0, J33, np.sin(qm[2]), J35],
            [0, 1, J43, np.cos(qm[2]), J45],
        ],
        dtype=float,
    )
    q_min = np.array([qm[5], qm[6], q[7], 0.0, q[8]], dtype=float)
    projection = np.eye(5) - np.linalg.solve(M, Ji.T) @ np.linalg.solve(Ji @ np.linalg.solve(M, Ji.T), Ji)
    Qp = projection @ q_min

    q0 = np.zeros(10)
    q0[:5] = qm[:5]
    q0[5] = 0.0
    q0[6] = 0.0
    q0[7] = Qp[2]
    q0[8] = Qp[3]
    q0[9] = Qp[4]
    return q0


def change_leg_double(q: np.ndarray) -> np.ndarray:
    q0 = np.array(q, dtype=float)
    q0[5] = 0.0
    q0[6] = 0.0
    return q0


def make_phase_events(phase: int, start_t: float, min_event_dt: float):
    if phase == 1:
        def event(t, q):
            if t <= start_t + min_event_dt:
                return -1.0
            return clutch_dl1(t, q)

        event.terminal = True
        event.direction = 0
        return [event]

    if phase == 2:
        def event_right(t, q):
            return detect_collision(t, q)[0]

        def event_left(t, q):
            return detect_collision(t, q)[1]

        event_right.terminal = True
        event_right.direction = -1
        event_left.terminal = True
        event_left.direction = -1
        return [event_right, event_left]

    def event_end_double(t, q):
        if t <= start_t + min_event_dt:
            return 1000.0
        return end_double_event(t, q)

    event_end_double.terminal = True
    event_end_double.direction = -1
    return [event_end_double]


def integrate_phase(phase: int, q0: np.ndarray, t0: float, tend: float, tdiv: float, reltol: float, abstol: float):
    events = make_phase_events(phase, t0, 10 * tdiv)
    # MATLAB receives tspan=t0:tdiv:tend.  Matching that sampled output is
    # more important than forcing Python's internal steps to the same grid.
    n_eval = int(np.floor((tend - t0) / tdiv + 1e-9)) + 1
    t_eval = t0 + np.arange(n_eval) * tdiv
    t_eval = t_eval[t_eval <= tend + 1e-12]
    if t_eval[-1] > tend:
        t_eval[-1] = tend
    sol = solve_ivp(
        rhs_for_phase(phase),
        (t0, tend),
        q0,
        method="DOP853",
        t_eval=t_eval,
        events=events,
        rtol=reltol,
        atol=np.full(10, abstol),
        dense_output=True,
        max_step=1e-2,
    )
    event_index = None
    event_time = None
    if sol.t_events:
        for i, te in enumerate(sol.t_events):
            if len(te) > 0:
                event_index = i + 1
                event_time = float(te[0])
                break

    T = sol.t
    Q = sol.y.T
    if event_time is not None and (len(T) == 0 or abs(T[-1] - event_time) > 1e-11):
        T = np.append(T, event_time)
        Q = np.vstack([Q, sol.sol(event_time)])
    return T, Q, event_index


def simulate(
        q0: np.ndarray | None = None,
        phase: int = 1,
        maxstep: int = 200,
        tstt: float = 0.0,
        tend: float = 10.0,
        tdiv: float = 1e-3,
        reltol: float = 1e-3,
        abstol: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if q0 is None:
        q0 = np.array([0, 0, 0, P.L_0, P.L_0, 0, 0, 0, 0, 0], dtype=float)

    time_parts: list[np.ndarray] = []
    result_parts: list[np.ndarray] = []
    phase_parts: list[np.ndarray] = []
    t0 = tstt

    for step in tqdm(range(1, maxstep + 1)):
        T, Q, event_index = integrate_phase(phase, q0, t0, tend, tdiv, reltol, abstol)
        if step > 1 and len(T) > 1:
            T_store, Q_store = T[1:], Q[1:]
        else:
            T_store, Q_store = T, Q
        time_parts.append(T_store)
        result_parts.append(Q_store)
        phase_parts.append(np.full(len(T_store), phase, dtype=int))

        # print(f"[Phase {phase}]: step = {step:3d}, time: {T[-1]:.8f}")
        if tend - math.floor(T[-1] / tdiv) * tdiv <= tdiv or step == maxstep:
            break

        t0 = T[-1]
        q_end = Q[-1]
        if phase == 1 and event_index is not None:
            q0 = change_leg_clutch(q_end)
            phase = 2
        elif phase == 2 and event_index is not None:
            if event_index == 1:
                q0 = change_leg(q_end)
                phase = 3
            elif event_index == 2:
                # print("[EXIT]: left leg collision detected. Ending simulation.")
                break
        elif phase == 3 and event_index is not None:
            q0 = change_leg_double(q_end)
            phase = 1
        else:
            break

    return np.concatenate(time_parts), np.vstack(result_parts), np.concatenate(phase_parts)


def integrate_no_clutch_phase(single: int, q0: np.ndarray, t0: float, tend: float, tdiv: float, reltol: float,
                              abstol: float):
    if single == 1:
        phase = 1
        events = make_phase_events(2, t0, 10 * tdiv)
    else:
        phase = 3
        events = make_phase_events(3, t0, 10 * tdiv)

    n_eval = int(np.floor((tend - t0) / tdiv + 1e-9)) + 1
    t_eval = t0 + np.arange(n_eval) * tdiv
    t_eval = t_eval[t_eval <= tend + 1e-12]
    if t_eval[-1] > tend:
        t_eval[-1] = tend

    sol = solve_ivp(
        rhs_for_phase(phase),
        (t0, tend),
        q0,
        method="DOP853",
        t_eval=t_eval,
        events=events,
        rtol=reltol,
        atol=np.full(10, abstol),
        dense_output=True,
        max_step=1e-2,
    )
    event_index = None
    event_time = None
    if sol.t_events:
        for i, te in enumerate(sol.t_events):
            if len(te) > 0:
                event_index = i + 1
                event_time = float(te[0])
                break

    T = sol.t
    Q = sol.y.T
    if event_time is not None and (len(T) == 0 or abs(T[-1] - event_time) > 1e-11):
        T = np.append(T, event_time)
        Q = np.vstack([Q, sol.sol(event_time)])
    return T, Q, event_index


def simulate_no_clutch(
        q0: np.ndarray | None = None,
        single: int = 1,
        maxstep: int = 200,
        tstt: float = 0.0,
        tend: float = 10.0,
        tdiv: float = 1e-3,
        reltol: float = 1e-3,
        abstol: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if q0 is None:
        q0 = np.array([0, 0, 0, P.L_0, P.L_0, 0, 0, 0.1, 0, 0], dtype=float)

    time_parts: list[np.ndarray] = []
    result_parts: list[np.ndarray] = []
    phase_parts: list[np.ndarray] = []
    t0 = tstt

    for step in tqdm(range(1, maxstep + 1)):
        T, Q, event_index = integrate_no_clutch_phase(single, q0, t0, tend, tdiv, reltol, abstol)
        if step > 1 and len(T) > 1:
            T_store, Q_store = T[1:], Q[1:]
        else:
            T_store, Q_store = T, Q
        time_parts.append(T_store)
        result_parts.append(Q_store)
        phase_parts.append(np.full(len(T_store), single, dtype=int))

        # print(f"[No Clutch]: step = {step:3d}, time: {T[-1]:.8f}")
        if tend - math.floor(T[-1] / tdiv) * tdiv <= tdiv or step == maxstep:
            break

        t0 = T[-1]
        q_end = Q[-1]
        if single == 1 and event_index is not None:
            if event_index == 1:
                q0 = change_leg(q_end)
                single = 0
            elif event_index == 2:
                print("[EXIT]: left leg collision detected. Ending no-clutch simulation.")
                break
        elif single == 0 and event_index is not None:
            q0 = change_leg_double(q_end)
            single = 1
        else:
            break

    return np.concatenate(time_parts), np.vstack(result_parts), np.concatenate(phase_parts)


def energy(q: np.ndarray, t: np.ndarray, phi: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    m, m_h, I_c, a, g = P.m, P.m_h, P.I_c, P.a, P.g
    alpha, L_0, k, c, F0 = P.alpha, P.L_0, P.k, P.c, P.F_0
    if phi is None:
        phi = P.phi
    e1 = np.array([1.0, 0.0])
    e2 = np.array([0.0, 1.0])
    gravity_direction = np.sin(phi) * e1 - np.cos(phi) * e2
    T_all = np.zeros(len(q))
    V_gravity_all = np.zeros(len(q))
    V_spring_all = np.zeros(len(q))
    D_all = np.zeros(len(q))

    for i, row in enumerate(q):
        x, z, theta, L1, L2, dx, dz, dtheta, dL1, dL2 = row
        rH = (x + L1 * np.sin(theta)) * e1 + (z + L1 * np.cos(theta)) * e2
        vH = np.array(
            [
                dx + dL1 * np.sin(theta) + L1 * dtheta * np.cos(theta),
                dz + dL1 * np.cos(theta) - L1 * dtheta * np.sin(theta),
            ]
        )
        r1 = rH + (L_0 - a) * np.sin(theta + alpha) * e1 + (L_0 - a) * np.cos(theta + alpha) * e2
        r2 = rH + (L_0 - a) * np.sin(theta + 2 * alpha) * e1 + (L_0 - a) * np.cos(theta + 2 * alpha) * e2
        r3 = rH + (L_0 - a) * np.sin(theta + 3 * alpha) * e1 + (L_0 - a) * np.cos(theta + 3 * alpha) * e2
        r4 = rH + (L1 - a) * np.sin(theta + 4 * alpha) * e1 + (L1 - a) * np.cos(theta + 4 * alpha) * e2
        r5 = rH - (L2 - a) * np.sin(theta + alpha) * e1 - (L2 - a) * np.cos(theta + alpha) * e2
        r6 = rH - (L_0 - a) * np.sin(theta + 2 * alpha) * e1 - (L_0 - a) * np.cos(theta + 2 * alpha) * e2
        r7 = rH - (L_0 - a) * np.sin(theta + 3 * alpha) * e1 - (L_0 - a) * np.cos(theta + 3 * alpha) * e2
        r8 = rH - (L_0 - a) * np.sin(theta + 4 * alpha) * e1 - (L_0 - a) * np.cos(theta + 4 * alpha) * e2

        v1 = vH + (L_0 - a) * np.cos(theta + alpha) * dtheta * e1 - (L_0 - a) * np.sin(theta + alpha) * dtheta * e2
        v2 = vH + (L_0 - a) * np.cos(theta + 2 * alpha) * dtheta * e1 - (L_0 - a) * np.sin(
            theta + 2 * alpha) * dtheta * e2
        v3 = vH + (L_0 - a) * np.cos(theta + 3 * alpha) * dtheta * e1 - (L_0 - a) * np.sin(
            theta + 3 * alpha) * dtheta * e2
        v4 = vH + (L1 - a) * np.cos(theta + 4 * alpha) * dtheta * e1 - (L1 - a) * np.sin(
            theta + 4 * alpha) * dtheta * e2
        v5 = vH - (L2 - a) * np.cos(theta + alpha) * dtheta * e1 + (L2 - a) * np.sin(theta + alpha) * dtheta * e2
        v6 = vH - (L_0 - a) * np.cos(theta + 2 * alpha) * dtheta * e1 + (L_0 - a) * np.sin(
            theta + 2 * alpha) * dtheta * e2
        v7 = vH - (L_0 - a) * np.cos(theta + 3 * alpha) * dtheta * e1 + (L_0 - a) * np.sin(
            theta + 3 * alpha) * dtheta * e2
        v8 = vH - (L_0 - a) * np.cos(theta + 4 * alpha) * dtheta * e1 + (L_0 - a) * np.sin(
            theta + 4 * alpha) * dtheta * e2

        T_all[i] = 0.5 * m_h * np.dot(vH, vH) + 0.5 * I_c * dtheta ** 2
        T_all[i] += 0.5 * m * sum(np.dot(v, v) for v in (v1, v2, v3, v4, v5, v6, v7, v8))
        V_gravity_all[i] = -m_h * g * np.dot(rH, gravity_direction)
        V_gravity_all[i] -= m * g * sum(np.dot(r, gravity_direction) for r in (r1, r2, r3, r4, r5, r6, r7, r8))
        V_spring_all[i] = 0.5 * k * (L_0 - L1) ** 2 + F0 * (L_0 - L1)
        V_spring_all[i] += 0.5 * k * (L_0 - L2) ** 2 + F0 * (L_0 - L2)
        D_all[i] = c * (dL1 ** 2 + dL2 ** 2)

    E_dissipated = cumulative_trapezoid(D_all, t, initial=0.0)
    return T_all, V_gravity_all, V_spring_all, T_all + V_gravity_all + V_spring_all, E_dissipated


def l2_energy_terms(q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    L2 = q[:, 4]
    dL2 = q[:, 9]
    spring = 0.5 * P.k * (P.L_0 - L2) ** 2 + P.F_0 * (P.L_0 - L2)
    radial_kinetic = 0.5 * P.m * dL2 ** 2
    return spring, radial_kinetic, spring + radial_kinetic


def print_l2_energy_diagnostics(t: np.ndarray, q: np.ndarray, phase: np.ndarray, phi: float) -> None:
    spring2, kinetic2, total2 = l2_energy_terms(q)
    natural_frequency_hz = math.sqrt(P.k / P.m) / (2 * math.pi)
    damping_ratio = P.c / (2 * math.sqrt(P.k * P.m))
    print("\n[L2 diagnostics]")
    print(f"  sqrt(k/m)/(2*pi) = {natural_frequency_hz:.2f} Hz, damping ratio c/(2*sqrt(k*m)) = {damping_ratio:.3f}")
    print("  phase transition samples:")
    transition_indices = [
        int(idx)
        for idx in np.flatnonzero(phase[1:] != phase[:-1]) + 1
        if int(phase[idx - 1]) == 3 or int(phase[idx]) == 2
    ]
    for idx in transition_indices[-6:]:
        prev_phase = int(phase[idx - 1])
        next_phase = int(phase[idx])
        print(
            f"    t={t[idx]:.6f}s: phase {prev_phase}->{next_phase}, "
            f"L2={q[idx, 4]:.9f}m, dL2={q[idx, 9]:+.9f}m/s, "
            f"E_spring2={spring2[idx]:.9e}J, E_radial2={kinetic2[idx]:.9e}J, "
            f"E_L2_radial={total2[idx]:.9e}J"
        )

    clutched_entries = np.flatnonzero((phase[1:] == 2) & (phase[:-1] != 2)) + 1
    if len(clutched_entries) == 0:
        print("  no clutched single-stance phase found")
        return

    idx0 = int(clutched_entries[-1])
    next_transition = np.flatnonzero((np.arange(len(phase)) > idx0) & (phase != 2))
    idx1 = int(next_transition[0] - 1) if len(next_transition) else len(phase) - 1
    phase_slice = slice(idx0, idx1 + 1)
    d_total = total2[idx1] - total2[idx0]
    E_interval = energy(q[idx0:idx1 + 1], t[idx0:idx1 + 1], phi=phi)[3]
    d_full = E_interval[-1] - E_interval[0]
    d_diss = cumulative_trapezoid(P.c * q[phase_slice, 9] ** 2, t[phase_slice], initial=0.0)[-1]
    print("  last clutched single-stance interval:")
    print(
        f"    t={t[idx0]:.6f}..{t[idx1]:.6f}s, duration={t[idx1] - t[idx0]:.6f}s, "
        f"L2 range={np.ptp(q[phase_slice, 4]):.9e}m, dL2 range={np.ptp(q[phase_slice, 9]):.9e}m/s"
    )
    print(
        f"    E_L2_radial change={d_total:+.9e}J "
        f"(spring2 {spring2[idx0]:.9e}->{spring2[idx1]:.9e}J, "
        f"radial KE2 {kinetic2[idx0]:.9e}->{kinetic2[idx1]:.9e}J)"
    )
    print(f"    full mechanical energy change={d_full:+.9e}J, L2 damper integral={d_diss:.9e}J")


def lambda_for_sample(t: float, q: np.ndarray, phase: int) -> np.ndarray:
    if phase == 1:
        return rimless_single(t, q)[1]
    if phase == 2:
        return rimless_clutch(t, q)[1]
    return rimless_double(t, q)[1]


def world_coords(x: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return x * np.cos(P.phi) + z * np.sin(P.phi), z * np.cos(P.phi) - x * np.sin(P.phi)


def build_segments_group(idx, X0, Z0, X13, Z13, X57, Z57, X4, Z4, X8, Z8):
    def segcat(X1, Z1, X2, Z2):
        X1, Z1, X2, Z2 = map(lambda a: np.asarray(a).reshape(-1), (X1, Z1, X2, Z2))
        out_x = np.vstack([X1, X2, np.full_like(X1, np.nan)]).T.reshape(-1)
        out_z = np.vstack([Z1, Z2, np.full_like(Z1, np.nan)]).T.reshape(-1)
        return out_x, out_z

    if len(idx) == 0:
        return np.array([]), np.array([])
    parts = [
        segcat(X0[idx], Z0[idx], X13[idx, 0], Z13[idx, 0]),
        segcat(X0[idx], Z0[idx], X57[idx, 0], Z57[idx, 0]),
        segcat(X0[idx], Z0[idx], X4[idx], Z4[idx]),
        segcat(X0[idx], Z0[idx], X8[idx], Z8[idx]),
        segcat(X13[idx, 1], Z13[idx, 1], X57[idx, 2], Z57[idx, 2]),
        segcat(X13[idx, 2], Z13[idx, 2], X57[idx, 1], Z57[idx, 1]),
    ]
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


parser = argparse.ArgumentParser(description="Python port of clutch/main.m")
parser.add_argument("--tend", type=float, default=50.0)
parser.add_argument("--tdiv", type=float, default=1e-3)
parser.add_argument("--maxstep", type=int, default=200)
parser.add_argument("--make-animation", action="store_true")
parser.add_argument("--no-plots", action="store_true")
args = parser.parse_args()
# phi_clutch = math.radians(1.4)  # 1.39
# phi_no_clutch = math.radians(1.525)  # 1.496
phi_clutch = math.radians(5)  # 1.39
phi_no_clutch = math.radians(5)  # 1.496
P.phi = phi_clutch
time, result, phase_clutch = simulate(tend=args.tend, tdiv=args.tdiv, maxstep=args.maxstep)
print(time[-1])
# np.savez(ROOT / "simulation_results.npz", time=time, result=result, phase_clutch=phase_clutch)
# np.savetxt(
#     ROOT / "simulation_results.csv",
#     np.column_stack([time, phase_clutch, result]),
#     delimiter=",",
#     header="time,phase,x,z,theta,L1,L2,dx,dz,dtheta,dL1,dL2",
#     comments="",
# )
# print(f"Saved {len(time)} samples to simulation_results.npz and simulation_results.csv")
P.phi = phi_no_clutch
t_nc, result_nc, phase_no_clutch = simulate_no_clutch(tend=args.tend, tdiv=args.tdiv, maxstep=args.maxstep)
print(t_nc[-1])
# np.savez(ROOT / "simulation_results_no_clutch.npz", time=t_nc, result=result_nc, phase=phase_no_clutch)
# np.savetxt(
#     ROOT / "simulation_results_no_clutch.csv",
#     np.column_stack([t_nc, phase_no_clutch, result_nc]),
#     delimiter=",",
#     header="time,phase,x,z,theta,L1,L2,dx,dz,dtheta,dL1,dL2",
#     comments="",
# )
# print(
#     f"Saved {len(t_nc)} no-clutch samples to simulation_results_no_clutch.npz and simulation_results_no_clutch.csv")

t = time
q = result
q_nc = result_nc
FIG_DIR.mkdir(exist_ok=True)

touchdown_idx = np.where((phase_clutch[1:] == 3) & (phase_clutch[:-1] != 3))[0] + 1
if len(touchdown_idx) >= 3:
    window_start = t[touchdown_idx[-3]]
    window_end = t[touchdown_idx[-1]]
else:
    window_start = t[0]
    window_end = t[-1]
window_mask = (t >= window_start) & (t <= window_end)
touchdown_idx_nc = np.where((phase_no_clutch[1:] == 0) & (phase_no_clutch[:-1] != 0))[0] + 1
if len(touchdown_idx_nc) >= 3:
    window_start_nc = t_nc[touchdown_idx_nc[-3]]
    window_end_nc = t_nc[touchdown_idx_nc[-1]]
else:
    window_start_nc = t_nc[0]
    window_end_nc = t_nc[-1]
t_nc_shift = window_start - window_start_nc
t_nc_plot = t_nc + t_nc_shift
window_mask_nc = (t_nc >= window_start_nc) & (t_nc <= window_end_nc)
plot_window_end = max(window_end, window_end_nc + t_nc_shift)


def padded_limits(*arrays: np.ndarray, pad_fraction: float = 0.05) -> tuple[float, float]:
    data = np.concatenate([np.asarray(a, dtype=float).reshape(-1) for a in arrays])
    data = data[np.isfinite(data)]
    if data.size == 0:
        return -1.0, 1.0
    y_min = float(np.min(data))
    y_max = float(np.max(data))
    if np.isclose(y_min, y_max):
        pad = max(1e-6, abs(y_min) * 0.05)
    else:
        pad = (y_max - y_min) * pad_fraction
    return y_min - pad, y_max + pad


COLOR_1 = "blue"
COLOR_2 = "red"
COLOR_3 = "cyan"
COLOR_4 = "maroon"
theta_deg = np.rad2deg(q[:, 2])
dtheta_deg = np.rad2deg(q[:, 7])
theta_deg_nc = np.rad2deg(q_nc[:, 2])
dtheta_deg_nc = np.rad2deg(q_nc[:, 7])

# Plot GRF.
lam2 = np.zeros_like(t)
lam4 = np.zeros_like(t)
P.phi = phi_clutch
for i in tqdm(range(len(t)), desc="Computing GRF"):
    lam = lambda_for_sample(float(t[i]), q[i], int(phase_clutch[i]))
    lam2[i] = lam[1]
    if phase_clutch[i] == 3:
        lam4[i] = lam[3]
lam_total = lam2 + lam4
lam2_nc = np.zeros_like(t_nc)
lam4_nc = np.zeros_like(t_nc)
P.phi = phi_no_clutch
for i in tqdm(range(len(t_nc)), desc="Computing no-clutch GRF"):
    if phase_no_clutch[i] == 1:
        lam = rimless_single(float(t_nc[i]), q_nc[i])[1]
        lam2_nc[i] = lam[1]
    else:
        lam = rimless_double(float(t_nc[i]), q_nc[i])[1]
        lam2_nc[i] = lam[1]
        lam4_nc[i] = lam[3]
lam_total_nc = lam2_nc + lam4_nc

plt.figure(figsize=(4.5, 4))
plt.subplot(211)
plt.plot(t[window_mask], lam2[window_mask], color=COLOR_1, linewidth=1.5, label="Stance")
plt.plot(t[window_mask], lam4[window_mask], color=COLOR_2, linewidth=1.5, linestyle='--', label="Swing")
plt.plot(t[window_mask], lam_total[window_mask], color=COLOR_3, linewidth=1.5, linestyle=':', label="Total")
y_limits = padded_limits(
    lam2[window_mask], lam4[window_mask], lam_total[window_mask],
    lam2_nc[window_mask_nc], lam4_nc[window_mask_nc], lam_total_nc[window_mask_nc],
)
plt.fill_between(t, y_limits[0], y_limits[1], where=phase_clutch == 3, color="yellow", alpha=0.4, linewidth=0)
plt.ylabel("GRF [N]")
plt.ylim([-11, 40])
plt.text(26.4, 34, 'A)')
plt.xlim(window_start, plot_window_end)
plt.subplot(212)
plt.plot(t_nc_plot[window_mask_nc], lam2_nc[window_mask_nc],
         color=COLOR_1, linestyle="-", linewidth=1.2, label="Stance")
plt.plot(t_nc_plot[window_mask_nc], lam4_nc[window_mask_nc],
         color=COLOR_2, linestyle="--", linewidth=1.2, label="Swing")
plt.plot(t_nc_plot[window_mask_nc], lam_total_nc[window_mask_nc],
         color=COLOR_3, linestyle=":", linewidth=1.2, label="Total")
plt.xlim(window_start, plot_window_end)
y_limits = padded_limits(
    lam2_nc[window_mask_nc], lam4_nc[window_mask_nc], lam_total_nc[window_mask_nc],
)
plt.fill_between(t_nc_plot, y_limits[0], y_limits[1], where=(phase_no_clutch == 0), color="yellow", alpha=0.4, linewidth=0)
plt.xlabel("Time [s]")
plt.ylabel("GRF [N]")
plt.legend(loc=[0.01, 0.02], ncol=3)
plt.ylim([-11, 40])
plt.text(26.4, 35, 'B)')
# plt.tight_layout()
plt.savefig(FIG_DIR / "Lambda_Clutch_Phases.pdf")

# Plot energy components.
T_all, V_gravity, V_spring, E_total, _ = energy(q, t, phi=phi_clutch)
T_nc, V_gravity_nc, V_spring_nc, E_total_nc, _ = energy(q_nc, t_nc, phi=phi_no_clutch)
print_l2_energy_diagnostics(t, q, phase_clutch, phi=phi_clutch)
shift_Energy = 3
fig, ax = plt.subplots(figsize=(4, 3))
ax.plot(t[window_mask], T_all[window_mask], color=COLOR_1, linewidth=1.5, label="Kinetic")
ax.plot(t_nc_plot[window_mask_nc], T_nc[window_mask_nc],
        color=COLOR_1, linestyle="--", linewidth=1.2, label="_nolegend_")
ax.plot(t[window_mask], V_gravity[window_mask] - shift_Energy, color=COLOR_2, linewidth=1.5, label="Gravity")
ax.plot(t_nc_plot[window_mask_nc], V_gravity_nc[window_mask_nc] - V_gravity_nc[np.argmax(window_mask_nc)]
        + V_gravity[np.argmax(window_mask)] - shift_Energy,
        color=COLOR_2, linestyle="--", linewidth=1.2, label="_nolegend_")
ax.plot(t[window_mask], V_spring[window_mask], color=COLOR_3, linewidth=1.5, label="Spring")
ax.plot(t_nc_plot[window_mask_nc], V_spring_nc[window_mask_nc],
        color=COLOR_3, linestyle="--", linewidth=1.2, label="_nolegend_")
ax.plot(t[window_mask], E_total[window_mask] - E_total[np.argmax(window_mask)]
        + E_total_nc[np.argmax(window_mask_nc)] - shift_Energy, color=COLOR_4, linewidth=1.7, label="Total")
ax.plot(t_nc_plot[window_mask_nc], E_total_nc[window_mask_nc] - shift_Energy,
        color=COLOR_4, linestyle="--", linewidth=1.2, label="_nolegend_")
ax.set_xlim(window_start, plot_window_end)
ax.set_ylim(*padded_limits(
    T_all[window_mask], V_gravity[window_mask] - shift_Energy, V_spring[window_mask],
    E_total[window_mask] - shift_Energy,
    T_nc[window_mask_nc], V_gravity_nc[window_mask_nc] - shift_Energy, V_spring_nc[window_mask_nc],
    E_total_nc[window_mask_nc] - shift_Energy,
))
ax.set_xlabel("Time [s]")
ax.set_ylabel("Energy [J]")
ax.plot([0, 50], [0, 0], "k--")
ax.legend(loc=[0.01, 0.01], ncol=2)
# ax.grid(True)
ax.tick_params(labelsize=10)
fig.tight_layout()
fig.savefig(FIG_DIR / "TotalEnergy.pdf")



# Plot leg length and theta over the last two cycles.
fig, axes = plt.subplots(2, 1, figsize=(4, 3), sharex=True)
axes[0].plot(t[window_mask], q[window_mask, 3], color=COLOR_1, linewidth=1.5, label="Stance")
axes[0].plot(t[window_mask], q[window_mask, 4], color=COLOR_2, linewidth=1.5, label="Swing")
axes[0].plot(t_nc_plot[window_mask_nc], q_nc[window_mask_nc, 3], color=COLOR_1, linestyle="--", linewidth=1.2, label="_nolegend_")
axes[0].plot(t_nc_plot[window_mask_nc], q_nc[window_mask_nc, 4], color=COLOR_2, linestyle="--", linewidth=1.2, label="_nolegend_")
axes[0].set_xlim(window_start, plot_window_end)
axes[0].set_ylim(*padded_limits(q[window_mask, 3], q[window_mask, 4], q_nc[window_mask_nc, 3], q_nc[window_mask_nc, 4]))
axes[0].set_ylabel("Leg [m]")
axes[0].set_ylim([0.215, 0.24])
axes[0].legend(loc=[0.01, 0.05], ncol=2)
# axes[0].grid(True)
axes[0].tick_params(labelsize=9)
axes[1].plot(t[window_mask], theta_deg[window_mask], color=COLOR_1, linewidth=1.5)
axes[1].plot(t_nc_plot[window_mask_nc], theta_deg_nc[window_mask_nc], color=COLOR_1, linestyle="--", linewidth=1.2)
axes[1].set_xlim(window_start, plot_window_end)
axes[1].set_ylim(*padded_limits(theta_deg[window_mask], theta_deg_nc[window_mask_nc]))
axes[1].set_xlabel("Time [s]")
axes[1].set_ylabel(r"$\theta$ [°]")
# axes[1].grid(True)
axes[1].tick_params(labelsize=9)
fig.tight_layout()
fig.savefig(FIG_DIR / "LegLength_Theta_LastTwoCycles.pdf")




fig, ax = plt.subplots(figsize=(4, 3))
if len(touchdown_idx) >= 3:
    window_start = t[touchdown_idx[-2]]
    window_end = t[touchdown_idx[-1]]
else:
    window_start = t[0]
    window_end = t[-1]
window_mask = (t >= window_start) & (t <= window_end)
window_mask[np.argmax(window_mask)-1] = True
window_mask[np.argmax(window_mask)-1] = True
phase_window_mask = window_mask.copy()
if len(touchdown_idx_nc) >= 3:
    window_start_nc = t_nc[touchdown_idx_nc[-2]]
    window_end_nc = t_nc[touchdown_idx_nc[-1]]
else:
    window_start_nc = t_nc[0]
    window_end_nc = t_nc[-1]
t_nc_shift = window_start - window_start_nc
t_nc_plot = t_nc + t_nc_shift
window_mask_nc = (t_nc >= window_start_nc) & (t_nc <= window_end_nc)
window_mask_nc[np.argmax(window_mask_nc)-1] = True
window_mask_nc[np.argmax(window_mask_nc)-1] = True
ax.plot(t[window_mask], E_total[window_mask] - E_total[np.argmax(window_mask)-1]
        + E_total_nc[np.argmax(window_mask_nc)-1] - shift_Energy, color=COLOR_4, linewidth=1.7, label="Energy recycling")
ax.plot(t_nc_plot[window_mask_nc], E_total_nc[window_mask_nc] - shift_Energy,
        color='b', linestyle="--", linewidth=1.2, label="Viscoelastic")
ax.set_xlim(window_start, window_end)
ax.legend(loc=[0.4, 0.65], ncol=1)
ax.tick_params(labelsize=10)
fig.tight_layout()
fig.savefig(FIG_DIR / "TotalEnergy_detail.pdf")


plt.figure()
plt.plot(t[48730:]-t[48730], E_total[48730:]-E_total[48730], 'b')
plt.plot(t_nc[48974:]-t_nc[48974], E_total_nc[48974:]-E_total_nc[48974], 'r--')


plt.figure()
plt.plot(t[47490:]-t[47490], E_total[47490:]-E_total[47490], 'b')
plt.plot(t_nc[48095:]-t_nc[48095], E_total_nc[48095:]-E_total_nc[48095], 'r--')

# Plot phase-domain development.
fig = plt.figure(figsize=(7, 3))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.05], wspace=0.32)
fig.subplots_adjust(bottom=0.15)
ax1 = fig.add_subplot(gs[0, 0])
ax2 = fig.add_subplot(gs[0, 1])
cax = fig.add_subplot(gs[0, 2])
time_min = min(float(t[0]), float(t_nc[0]))
time_max = max(float(t[-1]), float(t_nc[-1]))
points = ax1.scatter(theta_deg, dtheta_deg, c=t, s=8, cmap="viridis", linewidths=0, vmin=time_min, vmax=time_max)
ax2.scatter(theta_deg_nc, dtheta_deg_nc, c=t_nc, s=8, cmap="viridis", linewidths=0, vmin=time_min, vmax=time_max)


def plot_last_two_cycles(ax, theta_values: np.ndarray, dtheta_values: np.ndarray, td_idx: np.ndarray, linestyle: str) -> None:
    if len(td_idx) < 3:
        return
    for start_idx, end_idx in zip(td_idx[-3:-1], td_idx[-2:]):
        cycle_slice = slice(start_idx, end_idx + 1)
        ax.plot(theta_values[cycle_slice], dtheta_values[cycle_slice], color=COLOR_2, linestyle=linestyle, linewidth=1.5)
        ax.plot(
            [theta_values[end_idx], theta_values[start_idx]],
            [dtheta_values[end_idx], dtheta_values[start_idx]],
            color=COLOR_2,
            linestyle=linestyle,
            linewidth=1.2,
        )


plot_last_two_cycles(ax1, theta_deg, dtheta_deg, touchdown_idx, "-")
plot_last_two_cycles(ax2, theta_deg_nc, dtheta_deg_nc, touchdown_idx_nc, "-")
x_limits = padded_limits(theta_deg, theta_deg_nc)
y_limits = padded_limits(dtheta_deg, dtheta_deg_nc)
for ax in (ax1, ax2):
    ax.set_xlim(*x_limits)
    ax.set_ylim(*y_limits)
    ax.set_xlabel(r"$\theta$ [°]")
    ax.tick_params(labelsize=10)
ax1.set_ylabel(r"$\dot{\theta}$ [°/s]")
ax2.set_ylabel("")
ax1.text(-28, 120, 'A)')
ax2.text(-28, 120, 'B)')
cbar = fig.colorbar(points, cax=cax)
cbar.set_label("Time [s]")
fig.savefig(FIG_DIR / "LimitCycle_PhaseDomain.pdf", bbox_inches="tight")



# import pickle
#
# # Save all current variables
# variables = {
#     k: v for k, v in globals().items()
#     if not k.startswith('_')
# }
#
# with open('saved_variables.pkl', 'wb') as f:
#     pickle.dump(variables, f)
#
# print("All variables saved!")