#!/usr/bin/env python3
"""Floquet multipliers of the 5 degree gait reached from theta=0, omega=0.25.

Both wheels use the equations and reset maps in BasinAttraction.py/main.py.
The Poincare section is immediately AFTER forward foot impact and leg relabeling.
New stance length equals L_0. The two contact constraints determine the other
length and both radial velocities from theta and omega: this is a 2D map.
Central differences of the COMPLETE event-driven return map include impact-time
changes, clutch engagement, and contact resets. No continuous-time-only Jacobian
is substituted. Multipliers describe the settled orbit, not the initial transient.
They are per step (45 degrees); full-revolution multipliers are lambda**8.
No flight phase is added. Existing simulation files are unchanged.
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

M_SPOKE = 37.8e-3  # kg, spoke mass
M_H = 1.8923  # kg, hub mass
I_C = 0.036  # kg m², hub inertia
A = 0.020  # m, spoke mass offset
G = 9.8  # m/s², gravity
ALPHA = pi / 4  # rad, spoke spacing
PHI = deg2rad(5.0)  # rad, slope
L_0 = 0.237  # m, unloaded spring
K = 2700.0  # N/m, spring stiffness
C = 10.0  # Ns/m, damping
F_0 = 0.0  # N, spring preload
THETA_INITIAL = deg2rad(0.0)  # rad, initial angle
OMEGA_INITIAL = 0.25  # rad/s, initial angular speed
MAX_SETTLE_STEPS = 150  # steps, settling limit
SETTLE_TOL = 1e-10  # scaled, fixed-point residual
SETTLE_COUNT = 3  # steps, consecutive converged returns
STEP_TIME_LIMIT = 5.0  # s, maximum duration per return
MAX_STEP = 0.005  # s, solver step limit
RTOL = 1e-10  # relative, integration tolerance
ATOL = 1e-12  # absolute, integration tolerance
EVENT_GUARD = 1e-8  # s, avoid repeated phase-start events
FD_STEP = 1e-5  # scaled, finite-difference perturbation
MAP_SCALE = array([1., sqrt(G / L_0)])  # rad, rad/s, coordinate scales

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


def impact_state(state):
    theta, omega = state
    length2 = L_0 * cos(theta) / cos(ALPHA + theta)  # m, old foot on ground
    radial_matrix = array([[sin(theta), -sin(ALPHA + theta)],
                           [cos(theta), -cos(ALPHA + theta)]])
    angular_terms = array([L_0 * cos(theta) - length2 * cos(ALPHA + theta),
                          -L_0 * sin(theta) + length2 * sin(ALPHA + theta)])
    rate1, rate2 = linalg.solve(radial_matrix, -angular_terms * omega)  # m/s, no slip
    return array([0., 0., theta, L_0, length2, 0., 0., omega, rate1, rate2])


def next_impact(q, clutch, phase=3, record=False):
    q = q.copy()
    q[:2] = 0.  # m, remove irrelevant translation
    t = 0.  # s, local step time
    functions = {1: rimless_single, 2: rimless_clutch, 3: rimless_double}
    time_parts, state_parts = [], []

    def rhs(t, q):
        return functions[phase](t, q)[0]

    def contact(t, q):
        return detect_collision(t, q)[0]

    def backward_contact(t, q):
        return detect_collision(t, q)[1]

    def locking(t, q):
        return -1e-9 if t <= phase_start + EVENT_GUARD else q[8]

    def release(t, q):
        return 1. if t <= phase_start + EVENT_GUARD else end_double_event(t, q)

    def reversal(t, q):
        return q[7]

    for event in (contact, backward_contact, locking, release, reversal):
        event.terminal = True
        event.direction = -1
    locking.direction = 1

    for transition in range(12):
        phase_start = t  # s, phase start
        events = [release, reversal] if phase == 3 else [contact, backward_contact, reversal]
        if clutch and phase == 1:
            events.append(locking)
        sol = solve_ivp(rhs, (t, STEP_TIME_LIMIT), q, method='DOP853', events=events,
                        rtol=RTOL, atol=ATOL, max_step=MAX_STEP)
        if not sol.success:
            raise RuntimeError(sol.message)
        if record:
            time_parts.append(sol.t)
            state_parts.append(sol.y.T)
        q = sol.y[:, -1]
        t = sol.t[-1]
        hit = next((events[i] for i, times in enumerate(sol.t_events) if len(times)), None)
        if hit is None or hit in (backward_contact, reversal):
            raise RuntimeError('No forward return: trajectory stalled, reversed, or timed out.')
        if hit is locking:
            q = change_leg_clutch(q)
            phase = 2
        elif hit is release:
            q = change_leg_double(q)
            phase = 1
        elif hit is contact:
            q = change_leg(q)
            if record:
                time_parts.append(array([t]))
                state_parts.append(q[None, :])
                return q, t, concatenate(time_parts), vstack(state_parts)
            return q, t
    raise RuntimeError('Too many phase transitions before a forward return.')


def return_map(state, clutch):
    q, period = next_impact(impact_state(state), clutch)
    return q[[2, 7]], period


def map_jacobian(state, clutch, step):
    jacobian = empty((2, 2))  # scaled, Poincare Jacobian
    for column in range(2):
        delta = zeros(2)
        delta[column] = step * MAP_SCALE[column]
        plus, _ = return_map(state + delta, clutch)
        minus, _ = return_map(state - delta, clutch)
        jacobian[:, column] = (plus - minus) / (2 * step) / MAP_SCALE
    return jacobian


# %% Settle the gait from the requested initial condition for BOTH wheels.
fixed_points, periods, histories = [], [], []
figure(figsize=(5, 3))
show(block=False)
for clutch, label, color in [(False, 'Spring-loaded', 'b'), (True, 'Clutch enabled', 'r')]:
    initial_state = array([0., 0., THETA_INITIAL, L_0, L_0, 0., 0., OMEGA_INITIAL, 0., 0.])
    q, _ = next_impact(initial_state, clutch, phase=1)
    errors = []
    consecutive = 0  # steps, convergence confirmation
    line, = semilogy([], [], color, label=label)
    xlabel('Step [1]')
    ylabel('Scaled return error [1]')
    legend()
    tight_layout()
    for iteration in tqdm(range(MAX_SETTLE_STEPS), desc=f'Settle {label}'):
        q_next, period = next_impact(q, clutch)
        # Verify that the 2D section reconstruction satisfies the impact constraints.
        reconstructed = impact_state(q_next[[2, 7]])
        if max(abs(reconstructed[[2, 3, 4, 7, 8, 9]] - q_next[[2, 3, 4, 7, 8, 9]])) > 1e-7:
            raise RuntimeError('Impact state is not on the assumed 2D Poincare section.')
        error = max(abs((q_next[[2, 7]] - q[[2, 7]]) / MAP_SCALE))
        errors.append(error)
        q = q_next
        line.set_data(arange(1, len(errors) + 1), errors)
        gca().relim()
        gca().autoscale_view()
        line.figure.canvas.draw_idle()
        line.figure.canvas.flush_events()
        pause(0.01)
        consecutive = consecutive + 1 if error < SETTLE_TOL else 0
        if consecutive >= SETTLE_COUNT:
            break
    else:
        raise RuntimeError('Gait did not settle; increase MAX_SETTLE_STEPS or inspect the trajectory.')
    fixed_points.append(q[[2, 7]].copy())
    periods.append(period)
    histories.append(array(errors))

fixed_point_no_clutch, fixed_point_clutch = fixed_points  # rad, rad/s, section states
period_no_clutch, period_clutch = periods  # s, per-step periods
settling_error_no_clutch, settling_error_clutch = histories  # scaled, return errors
folder = Path(__file__).resolve().parent
stamp = time.strftime('%m%d_%H%M_%S') + f'_{time.time_ns() % 1000000000:09d}'
filename = folder / f'floquet_multipliers_{stamp}'
savefig(str(filename) + '_settling.pdf')

# Central differences at three sizes check numerical sensitivity.
jacobians, multiplier_sets, differences, residuals = [], [], [], []
for clutch, state, label in [(False, fixed_point_no_clutch, 'Spring-loaded'),
                             (True, fixed_point_clutch, 'Clutch enabled')]:
    coarse = map_jacobian(state, clutch, 2 * FD_STEP)
    nominal = map_jacobian(state, clutch, FD_STEP)
    fine = map_jacobian(state, clutch, FD_STEP / 2)
    difference = max(abs(fine - nominal))  # scaled, finite-difference check
    point_next, period = return_map(state, clutch)
    residual = max(abs((point_next - state) / MAP_SCALE))
    multipliers = linalg.eigvals(fine)
    print(f'\n{label}: period={period:.10f} s; fixed point={state}')
    print(f'Multipliers per step: {multipliers}; magnitudes: {abs(multipliers)}')
    print(f'Spectral radius={max(abs(multipliers)):.8f}; fixed-point residual={residual:.3e}')
    print(f'Jacobian differences: 2h vs h={max(abs(coarse-nominal)):.3e}, '
          f'h vs h/2={difference:.3e}')
    if difference > 1e-4:
        raise RuntimeError('Finite-difference sensitivity is too large; refine solver/FD settings.')
    # Independent directional check of the local return-map linearization.
    delta = array([1.3, -0.7]) * FD_STEP
    perturbed, _ = return_map(state + delta * MAP_SCALE, clutch)
    linear_error = max(abs((perturbed - point_next) / MAP_SCALE - fine @ delta))
    if linear_error > 1e-6:
        raise RuntimeError('Directional return-map check failed.')
    print(f'Directional linearization error={linear_error:.3e}')
    jacobians.append(fine)
    multiplier_sets.append(multipliers)
    differences.append(difference)
    residuals.append(residual)

jacobian_scaled_no_clutch, jacobian_scaled_clutch = jacobians
jacobian_no_clutch = diag(MAP_SCALE) @ jacobian_scaled_no_clutch @ diag(1 / MAP_SCALE)
jacobian_clutch = diag(MAP_SCALE) @ jacobian_scaled_clutch @ diag(1 / MAP_SCALE)
multipliers_no_clutch, multipliers_clutch = multiplier_sets
revolution_multipliers_no_clutch = multipliers_no_clutch ** int(round(2*pi/ALPHA))
revolution_multipliers_clutch = multipliers_clutch ** int(round(2*pi/ALPHA))
spectral_radius_no_clutch = max(abs(multipliers_no_clutch))
spectral_radius_clutch = max(abs(multipliers_clutch))

# Floquet multipliers in the complex plane; unit circle is the stability boundary.
figure(figsize=(8, 3.5))
angle = linspace(0, 2*pi, 400)  # rad, unit circle
for panel, (values, label) in enumerate(((multipliers_no_clutch, 'wo clutch'),
                                         (multipliers_clutch, 'w clutch')), 1):
    subplot(1, 2, panel)
    plot(cos(angle), sin(angle), 'k--', linewidth=0.8)
    for index, value in enumerate(values):
        plot(value.real, value.imag, 'bx' if index == 0 else 'ro',
             markersize=8, label=f'{value:.2g}')
    xlabel('Real part [1]')
    ylabel('Imaginary part [1]')
    axis('equal')
    xlim([-1.15, 1.15])
    ylim([-1.15, 1.15])
    text(0.03, 0.95, label, transform=gca().transAxes, va='top')
    legend(loc=[0.0, 0], frameon=False, fontsize=8)
tight_layout()
gcf().canvas.draw_idle()
gcf().canvas.flush_events()
pause(0.01)

# One settled step, including the impact jump, for inspecting the periodic orbit.
figure(figsize=(5, 3))
for clutch, state, label, color in [(False, fixed_point_no_clutch, 'wo clutch', 'b'),
                                    (True, fixed_point_clutch, 'w clutch', 'r')]:
    _, _, orbit_time, orbit = next_impact(impact_state(state), clutch, record=True)
    plot(rad2deg(orbit[:, 2]), orbit[:, 7], color, label=label)
xlabel('Leg angle [deg]')
ylabel('Angular speed [rad/s]')
legend()
tight_layout()
