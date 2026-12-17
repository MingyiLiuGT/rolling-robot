#!/usr/bin/env python3
"""Numerical basin slice of the main.py hybrid model, with and without clutch.

Initial state: fixed stance foot, unloaded springs, zero radial speeds.
Axes: stance-leg angle and downhill angular speed. Classification uses the
post-impact Poincare state and step period, not merely survival. Gray points
are unresolved at the finite time/step limit, not assumed failures.
This is a two-dimensional slice of attraction to period-one downhill gaits.
Reversal, backward contact, or a spring shorter than half its unloaded length
counts as failure. Contact is monitored in both free and locked single support
to handle perturbed starts that reach the ground before the clutch engages.
Existing simulation files are left unchanged. No flight phase is added.
"""
from __future__ import annotations
import os
import time
from pathlib import Path
import numpy as np
from numpy import *
from scipy.integrate import solve_ivp
from tqdm import tqdm
import matplotlib

if not os.environ.get('MPLBACKEND'):
    matplotlib.use('MacOSX')
from matplotlib.pyplot import *
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

M_SPOKE = 37.8e-3  # kg, spoke mass
M_H = 1.8923  # kg, hub mass
I_C = 0.036  # kg m², hub inertia
A = 0.020  # m, spoke mass offset
G = 9.8  # m/s², gravity
ALPHA = pi / 4  # rad, spoke spacing
PHI = deg2rad(1.27)  # rad, slope; same as current main.py 1.25
L_0 = 0.237  # m, unloaded spring
K = 2700.0  # N/m, spring stiffness
C = 1  # 10.0  # Ns/m, damping
F_0 = 0.0  # N, spring preload
Num = 21  # 21
THETA_INITIAL = linspace(-21, 21, Num)  # deg, initial leg angles
OMEGA_INITIAL = linspace(0, 2, Num)  # rad/s, initial angular speeds
MAX_TIME = 30.0  # s, trajectory horizon
MAX_IMPACTS = 60  # steps, trajectory limit
MIN_IMPACTS = 8  # steps, minimum before convergence
CONVERGENCE_WINDOW = 4  # steps, consecutive Poincare samples
CONVERGENCE_TOL = 0.01  # fraction, scaled state/period tolerance
MAX_STEP = 0.02  # s, solver step limit
RTOL = 1e-6  # relative, integration tolerance
ATOL = 1e-8  # absolute, integration tolerance
EVENT_GUARD = 1e-6  # s, avoid immediate repeat events
STATE_SCALE = array([1., L_0, L_0, sqrt(G / L_0), sqrt(G * L_0), sqrt(G * L_0)])


# Status: -3 uncomputed, -2 invalid/solver failure, -1 failed, 0 unresolved, 1 converged.

def dynamics_mat(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m, m_h, I_c, a, g = M_SPOKE, M_H, I_C, A, G
    alpha, phi, k, c = ALPHA, PHI, K, C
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

    gravity_force = np.array(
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
    return M, B + gravity_force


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
    alpha = ALPHA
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


def detect_collision(_t: float, q: np.ndarray) -> np.ndarray:
    alpha, phi = ALPHA, PHI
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
    alpha = ALPHA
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


def trajectory(theta_initial, omega_initial, clutch):
    q = array([0., 0., theta_initial, L_0, L_0, 0., 0., omega_initial, 0., 0.])
    if min(detect_collision(0., q)) < -1e-9:
        return -2, 0, 0., full(6, nan), nan
    phase = 1  # index, free single support
    t = 0.  # s, elapsed time
    impacts = []  # states, immediately after forward impacts
    impact_times = []  # s, forward impacts
    functions = {1: rimless_single, 2: rimless_clutch, 3: rimless_double}

    def rhs(t, q):
        return functions[phase](t, q)[0]

    def right_contact(t, q):
        return detect_collision(t, q)[0]

    def left_contact(t, q):
        return detect_collision(t, q)[1]

    def radial_minimum(t, q):
        return -1e-9 if t <= phase_start + EVENT_GUARD else q[8]

    def release(t, q):
        return 1. if t <= phase_start + EVENT_GUARD else end_double_event(t, q)

    def reversal(t, q):
        return q[7]

    def collapsed_spring(t, q):
        return min(q[3:5]) - 0.5 * L_0

    for event in (right_contact, left_contact, radial_minimum, release, reversal, collapsed_spring):
        event.terminal = True
        event.direction = -1
    radial_minimum.direction = 1

    # Limit phase changes separately, so repeated contacts cannot run forever.
    for transition in range(4 * MAX_IMPACTS + 10):
        phase_start = t  # s, this phase start
        if phase == 3:
            events = [release, reversal, collapsed_spring]
        else:
            events = [right_contact, left_contact, reversal, collapsed_spring]
            if clutch and phase == 1:
                events.append(radial_minimum)
        sol = solve_ivp(rhs, (t, MAX_TIME), q, method='DOP853', events=events,
                        rtol=RTOL, atol=ATOL, max_step=MAX_STEP)
        q = sol.y[:, -1]
        t = sol.t[-1]
        last_state = impacts[-1] if impacts else full(6, nan)
        last_period = impact_times[-1] - impact_times[-2] if len(impacts) > 1 else nan
        if not sol.success or not all(isfinite(q)):
            return -2, len(impacts), t, last_state, last_period
        hit = next((events[i] for i, times in enumerate(sol.t_events) if len(times)), None)
        if hit is None:
            return 0, len(impacts), t, last_state, last_period
        if hit in (left_contact, reversal, collapsed_spring):
            return -1, len(impacts), t, last_state, last_period
        if hit is radial_minimum:
            q = change_leg_clutch(q)
            phase = 2
        elif hit is right_contact:
            q = change_leg(q)
            phase = 3
            impacts.append(q[[2, 3, 4, 7, 8, 9]].copy())
            impact_times.append(t)
            if len(impacts) >= MIN_IMPACTS:
                tail = array(impacts[-CONVERGENCE_WINDOW:]) / STATE_SCALE
                periods = diff(impact_times[-CONVERGENCE_WINDOW - 1:])
                state_error = max(abs(tail - tail[-1]))
                period_error = max(abs(periods - periods[-1])) / periods[-1]
                if state_error < CONVERGENCE_TOL and period_error < CONVERGENCE_TOL and q[7] > 0:
                    return 1, len(impacts), t, impacts[-1], periods[-1]
            if len(impacts) >= MAX_IMPACTS:
                return 0, len(impacts), t, impacts[-1], last_period
        elif hit is release:
            q = change_leg_double(q)
            phase = 1
        if t >= MAX_TIME:
            return 0, len(impacts), t, last_state, last_period
    return 0, len(impacts), t, last_state, last_period


# %% Run both models on exactly the same grid; results remain separate variables.
shape = (len(OMEGA_INITIAL), len(THETA_INITIAL))  # rows/columns, grid dimensions
basin_no_clutch = full(shape, -3, dtype=int)
basin_clutch = full(shape, -3, dtype=int)
impacts_no_clutch = zeros(shape, dtype=int)
impacts_clutch = zeros(shape, dtype=int)
time_no_clutch = full(shape, nan)
time_clutch = full(shape, nan)
state_no_clutch = full(shape + (6,), nan)
state_clutch = full(shape + (6,), nan)
period_no_clutch = full(shape, nan)
period_clutch = full(shape, nan)
colors = ['white', 'orange', 'lightgray', 'gray', 'royalblue']
labels = ['Uncomputed', 'Invalid / solver failure', 'Failed', 'Unresolved', 'Converged']
cmap = ListedColormap(colors)
norm = BoundaryNorm(arange(-3.5, 2), cmap.N)
figure(figsize=(9, 4))
images = []
for panel, (basin, label) in enumerate(((basin_no_clutch, 'wo clutch'),
                                        (basin_clutch, 'w clutch')), 1):
    subplot(1, 2, panel)
    images.append(pcolormesh(THETA_INITIAL, OMEGA_INITIAL, basin, shading='nearest', cmap=cmap, norm=norm))
    xlabel(r'Initial leg angle [$^\circ$]')
    ylabel('Initial angular speed [rad/s]')
    text(0.03, 0.95, label, transform=gca().transAxes, va='top')
figlegend(handles=[Patch(facecolor=colors[i], label=labels[i]) for i in range(1, 5)],
          loc='lower center', ncol=4, frameon=False, fontsize=8)
tight_layout(rect=(0, 0.08, 1, 1))
show(block=False)
images[0].figure.canvas.draw()
pause(0.01)

for row, omega in enumerate(tqdm(OMEGA_INITIAL, desc='Basin rows')):
    for column, theta in enumerate(THETA_INITIAL):
        for enabled, basin, counts, times, states, periods in (
                (False, basin_no_clutch, impacts_no_clutch, time_no_clutch, state_no_clutch, period_no_clutch),
                (True, basin_clutch, impacts_clutch, time_clutch, state_clutch, period_clutch)):
            status, count, duration, state, period = trajectory(deg2rad(theta), omega, enabled)
            basin[row, column] = status
            counts[row, column] = count
            times[row, column] = duration
            states[row, column] = state
            periods[row, column] = period
        # Refresh after each initial condition, rather than waiting for a full row.
        images[0].set_array(basin_no_clutch.ravel())
        images[1].set_array(basin_clutch.ravel())
        images[0].figure.canvas.draw()
        images[0].figure.canvas.flush_events()
        pause(0.01)

# Keep the completed figure open when running this file as a script.
show()
# savefig('BasinAttraction.pdf')




# %% Replot basin of attraction with estimated boundaries

figure(figsize=(8, 4))

subplot(1, 2, 1)
pcolormesh(THETA_INITIAL, OMEGA_INITIAL, basin_no_clutch, shading='nearest', cmap=cmap, norm=norm)
# contour(THETA_INITIAL, OMEGA_INITIAL, (basin_no_clutch == 1).astype(float), levels=[0.5], colors='black', linewidths=2)
xlabel(r'Initial leg angle [$^\circ$]')
ylabel('Initial angular speed [rad/s]')
title('Without clutch')

subplot(1, 2, 2)
pcolormesh(THETA_INITIAL, OMEGA_INITIAL, basin_clutch, shading='nearest', cmap=cmap, norm=norm)
# contour(THETA_INITIAL, OMEGA_INITIAL, (basin_clutch == 1).astype(float), levels=[0.5], colors='black', linewidths=2)
xlabel(r'Initial leg angle [$^\circ$]')
ylabel('Initial angular speed [rad/s]')
title('With clutch')

legend_handles = [Patch(facecolor=colors[i], label=labels[i]) for i in range(1, 5)]
legend_handles.append(Patch(facecolor='none', edgecolor='black', label='Estimated basin boundary'))
figlegend(handles=legend_handles, loc='lower center', ncol=5, frameon=False, fontsize=8)
tight_layout(rect=(0, 0.12, 1, 1))
show()
