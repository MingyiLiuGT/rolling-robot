#!/usr/bin/env python3
"""Measured mechanical energy; check the calibration assumptions below before use."""
from pathlib import Path
import csv
import os
from datetime import datetime
from numpy import *
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.signal import savgol_filter
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib

if not os.environ.get('MPLBACKEND'):
    matplotlib.use('MacOSX')
from matplotlib.pyplot import *

matplotlib.rcParams['figure.max_open_warning'] = 40  # figures, all-run inspection

M_H = 1.892  # kg, body mass
I_C = 0.036  # kg m², planar inertia
L_0 = 0.237  # m, unloaded length
K = 2700.0  # N/m, each spring
C = 8.0  # Ns/m, each damper
G = 9.81  # m/s², gravity
SCALE = 0.24e-3  # m/count, previous calibration; verify for this experiment
COM_OFFSET = array([0., 0., 0.])  # m, body-frame COM relative to tracked origin
SMOOTH_TIME = 0.055  # s, derivative smoothing
ROTATION_AXIS = 0  # index, world rolling axis (X for motion in Y-Z)
DT = 0.005  # s, shared sample interval
SHIFT_W = 2.95  # s, approximate controlled clock offset; refine per run
SHIFT_WO = -3.60  # s, approximate uncontrolled clock offset; refine per run
# Shifts are rounded to whole samples; rerun after changing them.
# RX/RY/RZ assumed to be a rotation vector in radians, NOT Euler angles.
# TX/TY/TZ assumed to locate the COM when COM_OFFSET is zero.
# Compression channels assumed to be absolute counts, zero at unloaded length.

folder = Path(__file__).resolve().parent


def load_mocap(filename):
    with (folder / filename).open(encoding='utf-8-sig') as f:
        rows = list(csv.reader(f))
    fs = float(rows[1][0])  # Hz, mocap header sample rate
    motion = array([[float(v) if v.strip() else 0.0 for v in row[:8]]
                    for row in rows[5:] if row and row[0].isdigit()])
    t = (motion[:, 0] - motion[0, 0]) / fs  # s, recorded frame time
    return motion, t, fs


def align_rows(n_motion, n_spring, shift):
    offset = int(round(shift / DT))  # samples, spring recording shift
    start_motion = 0  # samples, mocap reference
    start_spring = offset  # samples, aligned spring start
    start = maximum(start_motion, start_spring)  # index, overlap start
    end = minimum(start_motion + n_motion, start_spring + n_spring)
    if end <= start:
        raise ValueError('No overlapping rows; reduce SHIFT_W or SHIFT_WO.')
    t_motion = (arange(n_motion) + start_motion) * DT  # s, plot time
    t_spring = (arange(n_spring) + start_spring) * DT  # s, plot time
    motion_rows = slice(start - start_motion, end - start_motion)
    spring_rows = slice(start - start_spring, end - start_spring)
    return t_motion, t_spring, motion_rows, spring_rows


# ==================== With control ====================
motion_w, t_w, fs_w = load_mocap('control_mc.csv')
# ==================== Without control ====================
motion_wo, t_wo, fs_wo = load_mocap('no_control_mc.csv')
rotation_w = Rotation.from_rotvec(motion_w[:, 2:5])
position_w = motion_w[:, 5:8] / 1000 + rotation_w.apply(COM_OFFSET)  # m, COM
window_w = int(SMOOTH_TIME * fs_w) | 1  # samples, odd window
position_w = savgol_filter(position_w, window_w, 2, axis=0)
velocity_w = gradient(position_w, t_w, axis=0)  # m/s, COM velocity
# Relative rotations avoid angle wrapping and Euler derivative errors.
angular_velocity_w = (rotation_w[1:] * rotation_w[:-1].inv()).as_rotvec() / diff(t_w)[:, None]
omega_w = interp(t_w, (t_w[1:] + t_w[:-1]) / 2, angular_velocity_w[:, ROTATION_AXIS])
omega_w = savgol_filter(omega_w, window_w, 2)  # rad/s, planar speed

log_w = genfromtxt(folder / 'control.csv', delimiter=',', names=True)
t_log_w = log_w['time_s'] - log_w['time_s'][0]  # s, recorded sensor time
compression_log_w = column_stack([log_w[f'L{i}_compression'] for i in range(1, 9)]) * SCALE
compression_w = compression_log_w  # m, original rows
length_w = L_0 - compression_w  # m, measured spring lengths
extension_w = length_w - L_0  # m, spring deflection
extension_rate_w = gradient(savgol_filter(extension_w, window_w, 2, axis=0), t_log_w, axis=0)

# Fit the mean height trend along the principal horizontal travel direction.
# This estimates the slope only if mean COM clearance above the ramp is constant.
horizontal_w = position_w[:, :2] - position_w[0, :2]
_, _, directions_w = linalg.svd(horizontal_w, full_matrices=False)
distance_w = horizontal_w @ directions_w[0]  # m, horizontal travel
if distance_w[-1] < distance_w[0]:
    distance_w = -distance_w
slope_w, intercept_w = polyfit(distance_w, position_w[:, 2], 1)
phi_w = arctan(slope_w)  # rad, signed slope estimate
ramp_height_w = intercept_w + slope_w * distance_w  # m, fitted trend
clearance_vertical_w = position_w[:, 2] - ramp_height_w  # m, vertical residual
# Slope diagnostics only; gravity uses measured absolute COM height.
height_change_w = slope_w * (distance_w - distance_w[0]) + clearance_vertical_w - clearance_vertical_w[0]
kinetic_w = 0.5 * M_H * sum(velocity_w ** 2, axis=1) + 0.5 * I_C * omega_w ** 2
TZ_w = motion_w[:, 7] / 1000  # m, measured COM height
potential_g_w = M_H * G * TZ_w  # J, gravitational potential
potential_g_w -= potential_g_w[0]
potential_k_w = 0.5 * K * sum(extension_w ** 2, axis=1)
t_log_w = t_log_w + SHIFT_W  # s, approximate common clock
rows_w = (t_w >= t_log_w[0]) & (t_w <= t_log_w[-1])
t_total_w = t_w[rows_w]  # s, overlapping samples
potential_w = potential_g_w[rows_w] + interp(t_total_w, t_log_w, potential_k_w)
total_w = kinetic_w[rows_w] + potential_w  # J, overview only; refine each run below
loss_power_w = C * sum(extension_rate_w ** 2, axis=1)  # W, damping loss
loss_w = concatenate(([0.], cumsum(0.5 * (loss_power_w[1:] + loss_power_w[:-1]) * DT)))
# loss is available for inspection; it is not stored potential energy.
print(f'Estimated slope: {rad2deg(phi_w):.3f} deg; check clock alignment and calibration assumptions.')

rotation_wo = Rotation.from_rotvec(motion_wo[:, 2:5])
position_wo = motion_wo[:, 5:8] / 1000 + rotation_wo.apply(COM_OFFSET)  # m, COM
window_wo = int(SMOOTH_TIME * fs_wo) | 1  # samples, odd window
position_wo = savgol_filter(position_wo, window_wo, 2, axis=0)
velocity_wo = gradient(position_wo, t_wo, axis=0)  # m/s, COM velocity
# Relative rotations avoid angle wrapping and Euler derivative errors.
angular_velocity_wo = (rotation_wo[1:] * rotation_wo[:-1].inv()).as_rotvec() / diff(t_wo)[:, None]
omega_wo = interp(t_wo, (t_wo[1:] + t_wo[:-1]) / 2, angular_velocity_wo[:, ROTATION_AXIS])
omega_wo = savgol_filter(omega_wo, window_wo, 2)  # rad/s, planar speed

log_wo = genfromtxt(folder / 'no_control.csv', delimiter=',', names=True)
t_log_wo = log_wo['time_s'] - log_wo['time_s'][0]  # s, recorded sensor time
compression_log_wo = column_stack([log_wo[f'L{i}_compression'] for i in range(1, 9)]) * SCALE
compression_wo = compression_log_wo  # m, original rows
length_wo = L_0 - compression_wo  # m, measured spring lengths
extension_wo = length_wo - L_0  # m, spring deflection
extension_rate_wo = gradient(savgol_filter(extension_wo, window_wo, 2, axis=0), t_log_wo, axis=0)

# Fit the mean height trend along the principal horizontal travel direction.
# This estimates the slope only if mean COM clearance above the ramp is constant.
horizontal_wo = position_wo[:, :2] - position_wo[0, :2]
_, _, directions_wo = linalg.svd(horizontal_wo, full_matrices=False)
distance_wo = horizontal_wo @ directions_wo[0]  # m, horizontal travel
if distance_wo[-1] < distance_wo[0]:
    distance_wo = -distance_wo
slope_wo, intercept_wo = polyfit(distance_wo, position_wo[:, 2], 1)
phi_wo = arctan(slope_wo)  # rad, signed slope estimate
ramp_height_wo = intercept_wo + slope_wo * distance_wo  # m, fitted trend
clearance_vertical_wo = position_wo[:, 2] - ramp_height_wo  # m, vertical residual
# Slope diagnostics only; gravity uses measured absolute COM height.
height_change_wo = slope_wo * (distance_wo - distance_wo[0]) + clearance_vertical_wo - clearance_vertical_wo[0]
kinetic_wo = 0.5 * M_H * sum(velocity_wo ** 2, axis=1) + 0.5 * I_C * omega_wo ** 2
TZ_wo = motion_wo[:, 7] / 1000  # m, measured COM height
potential_g_wo = M_H * G * TZ_wo  # J, gravitational potential
potential_g_wo -= potential_g_wo[0]
potential_k_wo = 0.5 * K * sum(extension_wo ** 2, axis=1)
t_log_wo = t_log_wo + SHIFT_WO  # s, approximate common clock
rows_wo = (t_wo >= t_log_wo[0]) & (t_wo <= t_log_wo[-1])
t_total_wo = t_wo[rows_wo]  # s, overlapping samples
potential_wo = potential_g_wo[rows_wo] + interp(t_total_wo, t_log_wo, potential_k_wo)
total_wo = kinetic_wo[rows_wo] + potential_wo  # J, overview only; refine each run below
loss_power_wo = C * sum(extension_rate_wo ** 2, axis=1)  # W, damping loss
loss_wo = concatenate(([0.], cumsum(0.5 * (loss_power_wo[1:] + loss_power_wo[:-1]) * DT)))
# loss is available for inspection; it is not stored potential energy.
print(f'Estimated slope: {rad2deg(phi_wo):.3f} deg; check clock alignment and calibration assumptions.')

# ==================== New recordings: independent run settings ====================
# Only control.csv/control_mc.csv and no_control.csv/no_control_mc.csv are loaded.
# Runs are chronological attempts, including short attempts; the two groups have
# different counts, so equal run numbers do not identify matched experiments.
# Peak windows are mocap seconds. Spring search starts use the approximate common
# clock t_log above; raw sensor seconds are shown explicitly before adding SHIFT.
# A rising spring sample must exceed the minimum between the case window start
# and first kinetic peak by Energy_trigger. No common shift is reused across runs.
Energy_trigger = 0.005  # J, required spring energy increase
ALIGN_START = -0.2  # s, detail before first kinetic peak
COMPARE_END = 2.1  # s, total-energy comparison duration
DETAIL_YLIM = (-0.3, 1.1)  # J, detail limits; use None for automatic limits
alignment_stamp = datetime.now().strftime('%m%d_%H%M_%S_%f')  # timestamp, unique files

W1_PEAK_WINDOW = (6.130, 6.490)  # s, first kinetic peak
W1_SPRING_ONSET = 3.300 + SHIFT_W  # s, local spring search start
W1_TIME_TRIM = 0.0  # s, additional manual sensor shift
W1_GRAVITY_OFFSET = 0.0  # J, optional gravity reference adjustment
W1_END = 2.65  # s, detail after first peak

W2_PEAK_WINDOW = (17.395, 17.755)  # s, first kinetic peak
W2_SPRING_ONSET = 14.490 + SHIFT_W  # s, local spring search start
W2_TIME_TRIM = 0.0  # s, additional manual sensor shift
W2_GRAVITY_OFFSET = 0.0  # J, optional gravity reference adjustment
W2_END = 2.65  # s, detail after first peak

W3_PEAK_WINDOW = (28.360, 28.720)  # s, first kinetic peak
W3_SPRING_ONSET = 25.460 + SHIFT_W  # s, local spring search start
W3_TIME_TRIM = 0.0  # s, additional manual sensor shift
W3_GRAVITY_OFFSET = 0.0  # J, optional gravity reference adjustment
W3_END = 2.65  # s, detail after first peak; short attempt

W4_PEAK_WINDOW = (34.905, 35.265)  # s, first kinetic peak
W4_SPRING_ONSET = 32.000 + SHIFT_W  # s, local spring search start
W4_TIME_TRIM = 0.0  # s, additional manual sensor shift
W4_GRAVITY_OFFSET = 0.0  # J, optional gravity reference adjustment
W4_END = 2.65  # s, detail after first peak

W5_PEAK_WINDOW = (46.730, 47.090)  # s, first kinetic peak
W5_SPRING_ONSET = 43.880 + SHIFT_W  # s, local spring search start
W5_TIME_TRIM = 0.0  # s, additional manual sensor shift
W5_GRAVITY_OFFSET = 0.0  # J, optional gravity reference adjustment
W5_END = 2.65  # s, detail after first peak; short attempt

W6_PEAK_WINDOW = (53.445, 53.805)  # s, first kinetic peak
W6_SPRING_ONSET = 50.620 + SHIFT_W  # s, local spring search start
W6_TIME_TRIM = 0.0  # s, additional manual sensor shift
W6_GRAVITY_OFFSET = 0.0  # J, optional gravity reference adjustment
W6_END = 2.65  # s, detail after first peak

W7_PEAK_WINDOW = (62.620, 62.980)  # s, first kinetic peak
W7_SPRING_ONSET = 59.800 + SHIFT_W  # s, local spring search start
W7_TIME_TRIM = 0.0  # s, additional manual sensor shift
W7_GRAVITY_OFFSET = 0.0  # J, optional gravity reference adjustment
W7_END = 2.65  # s, detail after first peak

W8_PEAK_WINDOW = (72.065, 72.425)  # s, first kinetic peak
W8_SPRING_ONSET = 69.150 + SHIFT_W  # s, local spring search start
W8_TIME_TRIM = 0.0  # s, additional manual sensor shift
W8_GRAVITY_OFFSET = 0.0  # J, optional gravity reference adjustment
W8_END = 2.65  # s, detail after first peak; short attempt

W9_PEAK_WINDOW = (75.110, 75.470)  # s, first kinetic peak
W9_SPRING_ONSET = 72.200 + SHIFT_W  # s, local spring search start
W9_TIME_TRIM = 0.0  # s, additional manual sensor shift
W9_GRAVITY_OFFSET = 0.0  # J, optional gravity reference adjustment
W9_END = 2.65  # s, detail after first peak

W10_PEAK_WINDOW = (87.040, 87.400)  # s, first kinetic peak
W10_SPRING_ONSET = 84.230 + SHIFT_W  # s, local spring search start
W10_TIME_TRIM = 0.0  # s, additional manual sensor shift
W10_GRAVITY_OFFSET = 0.0  # J, optional gravity reference adjustment
W10_END = 2.65  # s, detail after first peak

WO1_PEAK_WINDOW = (7.180, 7.540)  # s, first kinetic peak
WO1_SPRING_ONSET = 10.690 + SHIFT_WO  # s, local spring search start
WO1_TIME_TRIM = 0.0  # s, additional manual sensor shift
WO1_GRAVITY_OFFSET = 0.0  # J, optional gravity reference adjustment
WO1_END = 2.65  # s, detail after first peak

WO2_PEAK_WINDOW = (16.930, 17.290)  # s, first kinetic peak
WO2_SPRING_ONSET = 20.570 + SHIFT_WO  # s, local spring search start
WO2_TIME_TRIM = 0.0  # s, additional manual sensor shift
WO2_GRAVITY_OFFSET = 0.0  # J, optional gravity reference adjustment
WO2_END = 2.65  # s, detail after first peak; short attempt

WO3_PEAK_WINDOW = (23.595, 23.955)  # s, first kinetic peak
WO3_SPRING_ONSET = 27.240 + SHIFT_WO  # s, local spring search start
WO3_TIME_TRIM = 0.0  # s, additional manual sensor shift
WO3_GRAVITY_OFFSET = 0.0  # J, optional gravity reference adjustment
WO3_END = 2.65  # s, detail after first peak

WO4_PEAK_WINDOW = (33.090, 33.450)  # s, first kinetic peak
WO4_SPRING_ONSET = 36.720 + SHIFT_WO  # s, local spring search start
WO4_TIME_TRIM = 0.0  # s, additional manual sensor shift
WO4_GRAVITY_OFFSET = 0.0  # J, optional gravity reference adjustment
WO4_END = 2.65  # s, detail after first peak

WO5_PEAK_WINDOW = (43.135, 43.495)  # s, first kinetic peak
WO5_SPRING_ONSET = 46.620 + SHIFT_WO  # s, local spring search start
WO5_TIME_TRIM = 0.0  # s, additional manual sensor shift
WO5_GRAVITY_OFFSET = 0.0  # J, optional gravity reference adjustment
WO5_END = 2.65  # s, detail after first peak

WO6_PEAK_WINDOW = (54.655, 55.015)  # s, first kinetic peak
WO6_SPRING_ONSET = 58.140 + SHIFT_WO  # s, local spring search start
WO6_TIME_TRIM = 0.0  # s, additional manual sensor shift
WO6_GRAVITY_OFFSET = 0.0  # J, optional gravity reference adjustment
WO6_END = 2.65  # s, detail after first peak

WO7_PEAK_WINDOW = (63.300, 63.660)  # s, first kinetic peak
WO7_SPRING_ONSET = 66.970 + SHIFT_WO  # s, local spring search start
WO7_TIME_TRIM = 0.0  # s, additional manual sensor shift
WO7_GRAVITY_OFFSET = 0.0  # J, optional gravity reference adjustment
WO7_END = 2.65  # s, detail after first peak

WO8_PEAK_WINDOW = (74.595, 74.955)  # s, first kinetic peak
WO8_SPRING_ONSET = 78.090 + SHIFT_WO  # s, local spring search start
WO8_TIME_TRIM = 0.0  # s, additional manual sensor shift
WO8_GRAVITY_OFFSET = 0.0  # J, optional gravity reference adjustment
WO8_END = 2.65  # s, detail after first peak

WO9_PEAK_WINDOW = (84.835, 85.195)  # s, first kinetic peak
WO9_SPRING_ONSET = 88.880 + SHIFT_WO  # s, local spring search start
WO9_TIME_TRIM = 0.0  # s, additional manual sensor shift
WO9_GRAVITY_OFFSET = 0.0  # J, optional gravity reference adjustment
WO9_END = 2.65  # s, detail after first peak

WO10_PEAK_WINDOW = (96.625, 96.985)  # s, first kinetic peak
WO10_SPRING_ONSET = 100.110 + SHIFT_WO  # s, local spring search start
WO10_TIME_TRIM = 0.0  # s, additional manual sensor shift
WO10_GRAVITY_OFFSET = 0.0  # J, optional gravity reference adjustment
WO10_END = 2.65  # s, detail after first peak

WO11_PEAK_WINDOW = (106.440, 106.800)  # s, first kinetic peak
WO11_SPRING_ONSET = 109.920 + SHIFT_WO  # s, local spring search start
WO11_TIME_TRIM = 0.0  # s, additional manual sensor shift
WO11_GRAVITY_OFFSET = 0.0  # J, optional gravity reference adjustment
WO11_END = 1.4  # s, short attempt; stop before handling

WO12_PEAK_WINDOW = (109.690, 110.050)  # s, first kinetic peak
WO12_SPRING_ONSET = 113.190 + SHIFT_WO  # s, local spring search start
WO12_TIME_TRIM = 0.0  # s, additional manual sensor shift
WO12_GRAVITY_OFFSET = 0.0  # J, optional gravity reference adjustment
WO12_END = 2.65  # s, detail after first peak

WO13_PEAK_WINDOW = (116.015, 116.375)  # s, first kinetic peak
WO13_SPRING_ONSET = 119.500 + SHIFT_WO  # s, local spring search start
WO13_TIME_TRIM = 0.0  # s, additional manual sensor shift
WO13_GRAVITY_OFFSET = 0.0  # J, optional gravity reference adjustment
WO13_END = 2.65  # s, detail after first peak

WO14_PEAK_WINDOW = (125.120, 125.480)  # s, first kinetic peak
WO14_SPRING_ONSET = 128.770 + SHIFT_WO  # s, local spring search start
WO14_TIME_TRIM = 0.0  # s, additional manual sensor shift
WO14_GRAVITY_OFFSET = 0.0  # J, optional gravity reference adjustment
WO14_END = 2.65  # s, detail after first peak

WO15_PEAK_WINDOW = (136.300, 136.660)  # s, first kinetic peak
WO15_SPRING_ONSET = 139.790 + SHIFT_WO  # s, local spring search start
WO15_TIME_TRIM = 0.0  # s, additional manual sensor shift
WO15_GRAVITY_OFFSET = 0.0  # J, optional gravity reference adjustment
WO15_END = 1.7  # s, short attempt; stop before handling

WO16_PEAK_WINDOW = (141.415, 141.775)  # s, first kinetic peak
WO16_SPRING_ONSET = 145.040 + SHIFT_WO  # s, local spring search start
WO16_TIME_TRIM = 0.0  # s, additional manual sensor shift
WO16_GRAVITY_OFFSET = 0.0  # J, optional gravity reference adjustment
WO16_END = 2.65  # s, detail after first peak

WO17_PEAK_WINDOW = (152.095, 152.455)  # s, first kinetic peak
WO17_SPRING_ONSET = 155.580 + SHIFT_WO  # s, local spring search start
WO17_TIME_TRIM = 0.0  # s, additional manual sensor shift
WO17_GRAVITY_OFFSET = 0.0  # J, optional gravity reference adjustment
WO17_END = 2.65  # s, detail after first peak

WO18_PEAK_WINDOW = (162.980, 163.340)  # s, first kinetic peak
WO18_SPRING_ONSET = 166.900 + SHIFT_WO  # s, local spring search start
WO18_TIME_TRIM = 0.0  # s, additional manual sensor shift
WO18_GRAVITY_OFFSET = 0.0  # J, optional gravity reference adjustment
WO18_END = 2.65  # s, detail after first peak


def align_case(t_motion, kinetic, gravity, t_sensor, springs, peak_window,
               onset, trim, gravity_offset, end, manual_shift=0):
    # manual_shift: sensor rows added to the detected trigger index.
    peak_rows = flatnonzero((t_motion >= peak_window[0]) & (t_motion <= peak_window[1]))
    peak_time = t_motion[peak_rows[argmax(kinetic[peak_rows])]]  # s, first peak
    baseline_start = minimum(onset, peak_window[0])  # s, case start
    baseline_rows = (t_sensor >= baseline_start) & (t_sensor <= peak_time)
    spring_baseline = min(springs[baseline_rows])  # J, minimum through kinetic peak
    trigger_rows = flatnonzero((t_sensor >= onset) & (t_sensor <= onset + end)
                               & (springs > spring_baseline + Energy_trigger)
                               & concatenate(([False], diff(springs) > 0))) + manual_shift
    if not len(trigger_rows):
        raise ValueError(f'No spring trigger after {onset:.3f} s; adjust this run or Energy_trigger.')
    if not 0 <= trigger_rows[0] < len(t_sensor):
        raise IndexError('manual_shift moves the trigger outside the sensor recording.')
    trigger_time = t_sensor[trigger_rows[0]]  # s, manually selected spring row
    shift = peak_time - trigger_time + trim  # s, clock correction
    sensor_time = t_sensor + shift  # s, aligned sensor time
    keep = ((t_motion >= peak_time + ALIGN_START) & (t_motion <= peak_time + end)
            & (t_motion >= sensor_time[0]) & (t_motion <= sensor_time[-1]))
    time_case = t_motion[keep] - peak_time  # s, first kinetic peak at zero
    kinetic_case = kinetic[keep].copy()  # J, independent samples
    gravity_case = gravity[keep].copy() + gravity_offset  # J, original reference
    spring_case = interp(t_motion[keep], sensor_time, springs)  # J, aligned samples
    total_case = kinetic_case + gravity_case + spring_case  # J, recomputed energy
    return (time_case, kinetic_case, gravity_case, spring_case, total_case,
            peak_time, shift, spring_baseline, trigger_time)


# Independent arrays/scalars: edit manual_shift in each call, then rerun from here.
# manual_shift=1 selects the next sensor row (spring curve moves left).
# manual_shift=-2 selects two rows earlier (spring curve moves right).
# Use any integer row offset; the actual sensor timestamps determine the shift.

t_w1, kinetic_w1, gravity_w1, spring_w1, total_w1, peak_w1, shift_w1, baseline_w1, trigger_w1 = align_case(
    t_w, kinetic_w, potential_g_w, t_log_w, potential_k_w,
    W1_PEAK_WINDOW, W1_SPRING_ONSET, W1_TIME_TRIM, W1_GRAVITY_OFFSET, W1_END, manual_shift=0)
comparison_w1 = total_w1 - mean(total_w1[:100])  # J, same reference as previous overlay
t_w2, kinetic_w2, gravity_w2, spring_w2, total_w2, peak_w2, shift_w2, baseline_w2, trigger_w2 = align_case(
    t_w, kinetic_w, potential_g_w, t_log_w, potential_k_w,
    W2_PEAK_WINDOW, W2_SPRING_ONSET, W2_TIME_TRIM, W2_GRAVITY_OFFSET, W2_END, manual_shift=0)
comparison_w2 = total_w2 - mean(total_w2[:100])  # J, same reference as previous overlay
t_w3, kinetic_w3, gravity_w3, spring_w3, total_w3, peak_w3, shift_w3, baseline_w3, trigger_w3 = align_case(
    t_w, kinetic_w, potential_g_w, t_log_w, potential_k_w,
    W3_PEAK_WINDOW, W3_SPRING_ONSET, W3_TIME_TRIM, W3_GRAVITY_OFFSET, W3_END, manual_shift=0)
comparison_w3 = total_w3 - mean(total_w3[:100])  # J, same reference as previous overlay
t_w4, kinetic_w4, gravity_w4, spring_w4, total_w4, peak_w4, shift_w4, baseline_w4, trigger_w4 = align_case(
    t_w, kinetic_w, potential_g_w, t_log_w, potential_k_w,
    W4_PEAK_WINDOW, W4_SPRING_ONSET, W4_TIME_TRIM, W4_GRAVITY_OFFSET, W4_END, manual_shift=0)
comparison_w4 = total_w4 - mean(total_w4[:100])  # J, same reference as previous overlay
t_w5, kinetic_w5, gravity_w5, spring_w5, total_w5, peak_w5, shift_w5, baseline_w5, trigger_w5 = align_case(
    t_w, kinetic_w, potential_g_w, t_log_w, potential_k_w,
    W5_PEAK_WINDOW, W5_SPRING_ONSET, W5_TIME_TRIM, W5_GRAVITY_OFFSET, W5_END, manual_shift=0)
comparison_w5 = total_w5 - mean(total_w5[:100])  # J, same reference as previous overlay
t_w6, kinetic_w6, gravity_w6, spring_w6, total_w6, peak_w6, shift_w6, baseline_w6, trigger_w6 = align_case(
    t_w, kinetic_w, potential_g_w, t_log_w, potential_k_w,
    W6_PEAK_WINDOW, W6_SPRING_ONSET, W6_TIME_TRIM, W6_GRAVITY_OFFSET, W6_END, manual_shift=0)
comparison_w6 = total_w6 - mean(total_w6[:100])  # J, same reference as previous overlay
t_w7, kinetic_w7, gravity_w7, spring_w7, total_w7, peak_w7, shift_w7, baseline_w7, trigger_w7 = align_case(
    t_w, kinetic_w, potential_g_w, t_log_w, potential_k_w,
    W7_PEAK_WINDOW, W7_SPRING_ONSET, W7_TIME_TRIM, W7_GRAVITY_OFFSET, W7_END, manual_shift=0)
comparison_w7 = total_w7 - mean(total_w7[:100])  # J, same reference as previous overlay
t_w8, kinetic_w8, gravity_w8, spring_w8, total_w8, peak_w8, shift_w8, baseline_w8, trigger_w8 = align_case(
    t_w, kinetic_w, potential_g_w, t_log_w, potential_k_w,
    W8_PEAK_WINDOW, W8_SPRING_ONSET, W8_TIME_TRIM, W8_GRAVITY_OFFSET, W8_END, manual_shift=0)
comparison_w8 = total_w8 - mean(total_w8[:100])  # J, same reference as previous overlay
t_w9, kinetic_w9, gravity_w9, spring_w9, total_w9, peak_w9, shift_w9, baseline_w9, trigger_w9 = align_case(
    t_w, kinetic_w, potential_g_w, t_log_w, potential_k_w,
    W9_PEAK_WINDOW, W9_SPRING_ONSET, W9_TIME_TRIM, W9_GRAVITY_OFFSET, W9_END, manual_shift=0)
comparison_w9 = total_w9 - mean(total_w9[:100])  # J, same reference as previous overlay
t_w10, kinetic_w10, gravity_w10, spring_w10, total_w10, peak_w10, shift_w10, baseline_w10, trigger_w10 \
    = align_case(
    t_w, kinetic_w, potential_g_w, t_log_w, potential_k_w,
    W10_PEAK_WINDOW, W10_SPRING_ONSET, W10_TIME_TRIM, W10_GRAVITY_OFFSET, W10_END, manual_shift=0)
comparison_w10 = total_w10 - mean(total_w10[:100])  # J, same reference as previous overlay
t_wo1, kinetic_wo1, gravity_wo1, spring_wo1, total_wo1, peak_wo1, shift_wo1, baseline_wo1, trigger_wo1 \
    = align_case(
    t_wo, kinetic_wo, potential_g_wo, t_log_wo, potential_k_wo,
    WO1_PEAK_WINDOW, WO1_SPRING_ONSET, WO1_TIME_TRIM, WO1_GRAVITY_OFFSET, WO1_END, manual_shift=0)
comparison_wo1 = total_wo1 - mean(total_wo1[:100])  # J, same reference as previous overlay
t_wo2, kinetic_wo2, gravity_wo2, spring_wo2, total_wo2, peak_wo2, shift_wo2, baseline_wo2, trigger_wo2 \
    = align_case(
    t_wo, kinetic_wo, potential_g_wo, t_log_wo, potential_k_wo,
    WO2_PEAK_WINDOW, WO2_SPRING_ONSET, WO2_TIME_TRIM, WO2_GRAVITY_OFFSET, WO2_END, manual_shift=0)
comparison_wo2 = total_wo2 - mean(total_wo2[:100])  # J, same reference as previous overlay
t_wo3, kinetic_wo3, gravity_wo3, spring_wo3, total_wo3, peak_wo3, shift_wo3, baseline_wo3, trigger_wo3 \
    = align_case(
    t_wo, kinetic_wo, potential_g_wo, t_log_wo, potential_k_wo,
    WO3_PEAK_WINDOW, WO3_SPRING_ONSET, WO3_TIME_TRIM, WO3_GRAVITY_OFFSET, WO3_END, manual_shift=0)
comparison_wo3 = total_wo3 - mean(total_wo3[:100])  # J, same reference as previous overlay
t_wo4, kinetic_wo4, gravity_wo4, spring_wo4, total_wo4, peak_wo4, shift_wo4, baseline_wo4, trigger_wo4 \
    = align_case(
    t_wo, kinetic_wo, potential_g_wo, t_log_wo, potential_k_wo,
    WO4_PEAK_WINDOW, WO4_SPRING_ONSET, WO4_TIME_TRIM, WO4_GRAVITY_OFFSET, WO4_END, manual_shift=0)
comparison_wo4 = total_wo4 - mean(total_wo4[:100])  # J, same reference as previous overlay
t_wo5, kinetic_wo5, gravity_wo5, spring_wo5, total_wo5, peak_wo5, shift_wo5, baseline_wo5, trigger_wo5 \
    = align_case(
    t_wo, kinetic_wo, potential_g_wo, t_log_wo, potential_k_wo,
    WO5_PEAK_WINDOW, WO5_SPRING_ONSET, WO5_TIME_TRIM, WO5_GRAVITY_OFFSET, WO5_END, manual_shift=0)
comparison_wo5 = total_wo5 - mean(total_wo5[:100])  # J, same reference as previous overlay
t_wo6, kinetic_wo6, gravity_wo6, spring_wo6, total_wo6, peak_wo6, shift_wo6, baseline_wo6, trigger_wo6 \
    = align_case(t_wo, kinetic_wo, potential_g_wo, t_log_wo, potential_k_wo,
                 WO6_PEAK_WINDOW, WO6_SPRING_ONSET, WO6_TIME_TRIM, WO6_GRAVITY_OFFSET, WO6_END, manual_shift=0)
comparison_wo6 = total_wo6 - mean(total_wo6[:100])  # J, same reference as previous overlay
t_wo7, kinetic_wo7, gravity_wo7, spring_wo7, total_wo7, peak_wo7, shift_wo7, baseline_wo7, trigger_wo7 \
    = align_case(t_wo, kinetic_wo, potential_g_wo, t_log_wo, potential_k_wo,
                 WO7_PEAK_WINDOW, WO7_SPRING_ONSET, WO7_TIME_TRIM, WO7_GRAVITY_OFFSET, WO7_END, manual_shift=0)
comparison_wo7 = total_wo7 - mean(total_wo7[:100])  # J, same reference as previous overlay

t_wo8, kinetic_wo8, gravity_wo8, spring_wo8, total_wo8, peak_wo8, shift_wo8, baseline_wo8, trigger_wo8 \
    = align_case(t_wo, kinetic_wo, potential_g_wo, t_log_wo, potential_k_wo,
                 WO8_PEAK_WINDOW, WO8_SPRING_ONSET, WO8_TIME_TRIM, WO8_GRAVITY_OFFSET, WO8_END, manual_shift=3)
comparison_wo8 = total_wo8 - mean(total_wo8[:100])  # J, same reference as previous overlay
t_wo9, kinetic_wo9, gravity_wo9, spring_wo9, total_wo9, peak_wo9, shift_wo9, baseline_wo9, trigger_wo9 \
    = align_case(t_wo, kinetic_wo, potential_g_wo, t_log_wo, potential_k_wo,
                 WO9_PEAK_WINDOW, WO9_SPRING_ONSET, WO9_TIME_TRIM, WO9_GRAVITY_OFFSET, WO9_END, manual_shift=-4)
comparison_wo9 = total_wo9 - mean(total_wo9[:100])  # J, same reference as previous overlay

(t_wo10, kinetic_wo10, gravity_wo10, spring_wo10, total_wo10, peak_wo10,
 shift_wo10, baseline_wo10, trigger_wo10) \
    = align_case(t_wo, kinetic_wo, potential_g_wo, t_log_wo, potential_k_wo,
                 WO10_PEAK_WINDOW, WO10_SPRING_ONSET, WO10_TIME_TRIM, WO10_GRAVITY_OFFSET, WO10_END, manual_shift=0)
comparison_wo10 = total_wo10 - mean(total_wo10[:100])  # J, same reference as previous overlay

(t_wo11, kinetic_wo11, gravity_wo11, spring_wo11, total_wo11, peak_wo11,
 shift_wo11, baseline_wo11, trigger_wo11) \
    = align_case(t_wo, kinetic_wo, potential_g_wo, t_log_wo, potential_k_wo,
                 WO11_PEAK_WINDOW, WO11_SPRING_ONSET, WO11_TIME_TRIM, WO11_GRAVITY_OFFSET, WO11_END, manual_shift=0)
comparison_wo11 = total_wo11 - mean(total_wo11[:100])  # J, same reference as previous overlay

(t_wo12, kinetic_wo12, gravity_wo12, spring_wo12, total_wo12, peak_wo12,
 shift_wo12, baseline_wo12, trigger_wo12) \
    = align_case(t_wo, kinetic_wo, potential_g_wo, t_log_wo, potential_k_wo,
                 WO12_PEAK_WINDOW, WO12_SPRING_ONSET, WO12_TIME_TRIM, WO12_GRAVITY_OFFSET, WO12_END, manual_shift=0)
comparison_wo12 = total_wo12 - mean(total_wo12[:100])  # J, same reference as previous overlay

(t_wo13, kinetic_wo13, gravity_wo13, spring_wo13, total_wo13, peak_wo13,
 shift_wo13, baseline_wo13, trigger_wo13) \
    = align_case(t_wo, kinetic_wo, potential_g_wo, t_log_wo, potential_k_wo,
                 WO13_PEAK_WINDOW, WO13_SPRING_ONSET, WO13_TIME_TRIM, WO13_GRAVITY_OFFSET, WO13_END, manual_shift=0)
comparison_wo13 = total_wo13 - mean(total_wo13[:100])  # J, same reference as previous overlay
(t_wo14, kinetic_wo14, gravity_wo14, spring_wo14, total_wo14, peak_wo14,
 shift_wo14, baseline_wo14, trigger_wo14) \
    = align_case(t_wo, kinetic_wo, potential_g_wo, t_log_wo, potential_k_wo,
                 WO14_PEAK_WINDOW, WO14_SPRING_ONSET, WO14_TIME_TRIM, WO14_GRAVITY_OFFSET, WO14_END,
                 manual_shift=2)
comparison_wo14 = total_wo14 - mean(total_wo14[:100])  # J, same reference as previous overlay
(t_wo15, kinetic_wo15, gravity_wo15, spring_wo15, total_wo15, peak_wo15,
 shift_wo15, baseline_wo15, trigger_wo15) \
    = align_case(t_wo, kinetic_wo, potential_g_wo, t_log_wo, potential_k_wo,
                 WO15_PEAK_WINDOW, WO15_SPRING_ONSET, WO15_TIME_TRIM, WO15_GRAVITY_OFFSET, WO15_END, manual_shift=0)
comparison_wo15 = total_wo15 - mean(total_wo15[:100])  # J, same reference as previous overlay
(t_wo16, kinetic_wo16, gravity_wo16, spring_wo16, total_wo16, peak_wo16, shift_wo16,
 baseline_wo16, trigger_wo16) \
    = align_case(t_wo, kinetic_wo, potential_g_wo, t_log_wo, potential_k_wo,
                 WO16_PEAK_WINDOW, WO16_SPRING_ONSET, WO16_TIME_TRIM, WO16_GRAVITY_OFFSET, WO16_END, manual_shift=0)
comparison_wo16 = total_wo16 - mean(total_wo16[:100])  # J, same reference as previous overlay
(t_wo17, kinetic_wo17, gravity_wo17, spring_wo17, total_wo17, peak_wo17, shift_wo17,
 baseline_wo17, trigger_wo17) \
    = align_case(t_wo, kinetic_wo, potential_g_wo, t_log_wo, potential_k_wo,
                 WO17_PEAK_WINDOW, WO17_SPRING_ONSET, WO17_TIME_TRIM, WO17_GRAVITY_OFFSET, WO17_END, manual_shift=0)
comparison_wo17 = total_wo17 - mean(total_wo17[:100])  # J, same reference as previous overlay
(t_wo18, kinetic_wo18, gravity_wo18, spring_wo18, total_wo18, peak_wo18, shift_wo18,
 baseline_wo18, trigger_wo18) \
    = align_case(t_wo, kinetic_wo, potential_g_wo, t_log_wo, potential_k_wo,
                 WO18_PEAK_WINDOW, WO18_SPRING_ONSET, WO18_TIME_TRIM, WO18_GRAVITY_OFFSET, WO18_END,
                 manual_shift=6)
comparison_wo18 = total_wo18 - mean(total_wo18[:100])  # J, same reference as previous overlay

# Tuples collect references only; the results above remain independent variables.
runs_w = (
    ('w1', t_w1, kinetic_w1, gravity_w1, spring_w1, total_w1, peak_w1, shift_w1, baseline_w1, trigger_w1,
     comparison_w1),
    ('w2', t_w2, kinetic_w2, gravity_w2, spring_w2, total_w2, peak_w2, shift_w2, baseline_w2, trigger_w2,
     comparison_w2),
    ('w3 (short)', t_w3, kinetic_w3, gravity_w3, spring_w3,
     total_w3, peak_w3, shift_w3, baseline_w3, trigger_w3,
     comparison_w3),
    ('w4', t_w4, kinetic_w4, gravity_w4, spring_w4, total_w4, peak_w4, shift_w4, baseline_w4, trigger_w4,
     comparison_w4),
    ('w5 (short)', t_w5, kinetic_w5, gravity_w5, spring_w5,
     total_w5, peak_w5, shift_w5, baseline_w5, trigger_w5,
     comparison_w5),
    ('w6', t_w6, kinetic_w6, gravity_w6, spring_w6, total_w6, peak_w6, shift_w6, baseline_w6, trigger_w6,
     comparison_w6),
    ('w7', t_w7, kinetic_w7, gravity_w7, spring_w7, total_w7, peak_w7, shift_w7, baseline_w7, trigger_w7,
     comparison_w7),
    ('w8 (short)', t_w8, kinetic_w8, gravity_w8, spring_w8, total_w8,
     peak_w8, shift_w8, baseline_w8, trigger_w8,
     comparison_w8),
    ('w9', t_w9, kinetic_w9, gravity_w9, spring_w9, total_w9, peak_w9, shift_w9, baseline_w9, trigger_w9,
     comparison_w9),
    ('w10', t_w10, kinetic_w10, gravity_w10, spring_w10, total_w10, peak_w10,
     shift_w10, baseline_w10, trigger_w10,
     comparison_w10),
)
runs_wo = (
    ('wo1', t_wo1, kinetic_wo1, gravity_wo1, spring_wo1, total_wo1, peak_wo1,
     shift_wo1, baseline_wo1, trigger_wo1,
     comparison_wo1),
    ('wo2 (short)', t_wo2, kinetic_wo2, gravity_wo2, spring_wo2, total_wo2, peak_wo2, shift_wo2, baseline_wo2,
     trigger_wo2, comparison_wo2),
    ('wo3', t_wo3, kinetic_wo3, gravity_wo3, spring_wo3, total_wo3, peak_wo3,
     shift_wo3, baseline_wo3, trigger_wo3,
     comparison_wo3),
    ('wo4', t_wo4, kinetic_wo4, gravity_wo4, spring_wo4, total_wo4, peak_wo4,
     shift_wo4, baseline_wo4, trigger_wo4,
     comparison_wo4),
    ('wo5', t_wo5, kinetic_wo5, gravity_wo5, spring_wo5, total_wo5, peak_wo5,
     shift_wo5, baseline_wo5, trigger_wo5,
     comparison_wo5),
    ('wo6', t_wo6, kinetic_wo6, gravity_wo6, spring_wo6, total_wo6, peak_wo6,
     shift_wo6, baseline_wo6, trigger_wo6,
     comparison_wo6),
    ('wo7', t_wo7, kinetic_wo7, gravity_wo7, spring_wo7, total_wo7, peak_wo7,
     shift_wo7, baseline_wo7, trigger_wo7,
     comparison_wo7),
    ('wo8', t_wo8, kinetic_wo8, gravity_wo8, spring_wo8, total_wo8, peak_wo8,
     shift_wo8, baseline_wo8, trigger_wo8,
     comparison_wo8),
    ('wo9', t_wo9, kinetic_wo9, gravity_wo9, spring_wo9, total_wo9, peak_wo9,
     shift_wo9, baseline_wo9, trigger_wo9,
     comparison_wo9),
    ('wo10', t_wo10, kinetic_wo10, gravity_wo10, spring_wo10, total_wo10,
     peak_wo10, shift_wo10, baseline_wo10,
     trigger_wo10, comparison_wo10),
    ('wo11 (short)', t_wo11, kinetic_wo11, gravity_wo11, spring_wo11,
     total_wo11, peak_wo11, shift_wo11, baseline_wo11,
     trigger_wo11, comparison_wo11),
    ('wo12', t_wo12, kinetic_wo12, gravity_wo12, spring_wo12, total_wo12, peak_wo12, shift_wo12, baseline_wo12,
     trigger_wo12, comparison_wo12),
    ('wo13', t_wo13, kinetic_wo13, gravity_wo13, spring_wo13, total_wo13, peak_wo13, shift_wo13, baseline_wo13,
     trigger_wo13, comparison_wo13),
    ('wo14', t_wo14, kinetic_wo14, gravity_wo14, spring_wo14, total_wo14, peak_wo14, shift_wo14, baseline_wo14,
     trigger_wo14, comparison_wo14),
    ('wo15 (short)', t_wo15, kinetic_wo15, gravity_wo15, spring_wo15,
     total_wo15, peak_wo15, shift_wo15, baseline_wo15,
     trigger_wo15, comparison_wo15),
    ('wo16', t_wo16, kinetic_wo16, gravity_wo16, spring_wo16, total_wo16, peak_wo16, shift_wo16, baseline_wo16,
     trigger_wo16, comparison_wo16),
    ('wo17', t_wo17, kinetic_wo17, gravity_wo17, spring_wo17, total_wo17, peak_wo17, shift_wo17, baseline_wo17,
     trigger_wo17, comparison_wo17),
    ('wo18', t_wo18, kinetic_wo18, gravity_wo18, spring_wo18, total_wo18, peak_wo18, shift_wo18, baseline_wo18,
     trigger_wo18, comparison_wo18),
)

# All energy details, Figure 5 style: one figure per chronological case index.
# Eight extra uncontrolled cases have a single panel.
# with PdfPages(folder / f'energy_details_all_{alignment_stamp}.pdf') as detail_pdf:
for index in range(len(runs_wo)):
    pair = (runs_wo[index], runs_w[index]) if index < len(runs_w) else (runs_wo[index],)
    figure(figsize=(5, 4 if len(pair) == 2 else 2.5))
    for panel, run in enumerate(pair, 1):
        label, tc, kc, gc, sc, ec = run[:6]
        subplot(len(pair), 1, panel)
        plot(tc, kc, 'b', label='K')
        plot(tc, gc, 'r', label='G')
        plot(tc, sc, 'm', label='S')
        plot(tc, ec, 'k', label='T')
        axhline(0, color='k', linestyle='--', linewidth=0.8)
        axvline(0, color='k', linestyle=':', linewidth=0.8)
        ylabel('Energy [J]')
        xlim([ALIGN_START, tc[-1]])
        ylim(DETAIL_YLIM)
        text(0.97, 0.87, label, transform=gca().transAxes, ha='right')
        if panel == len(pair):
            legend(ncol=4, framealpha=0, edgecolor='none', loc='lower left')
            xlabel('Time from first kinetic maximum [s]')
    tight_layout()
    # savefig(folder / f'energy_detail_case{index+1}_{alignment_stamp}.pdf')
    # detail_pdf.savefig(gcf())
    # pause(1e-5)
#
# Figure 6 style: every total-energy curve, including the extra uncontrolled runs.
figure(figsize=(4, 2))
for index, run_wo in enumerate(runs_wo):
    if index in [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17]:
        pass
    else:
        plot(run_wo[1], run_wo[5] - mean(run_wo[5][:60]), 'b')
    if index in [1, 2, 4, 7, 9]:
        pass
    else:
        if index < len(runs_w):
            plot(runs_w[index][1], runs_w[index][5] - mean(runs_w[index][5][:60]), 'r')
        axhline(0, color='k', linestyle='--', linewidth=0.8)
xlim([0, 1.77])
ylim([-0.18, 0.084])
ylabel('Energy [J]')
xlabel('Time [s]')
legend(framealpha=0, edgecolor='none', fontsize=8)
tight_layout()
# savefig(folder / f'energy_compare_all_cases_{alignment_stamp}.pdf')
# savefig(folder / f'energy_compare_all_cases_{alignment_stamp}.png', dpi=130)
#
# Preserve the latest two-panel comparison style: all runs, independent of pairing.
figure(figsize=(6, 5))
for panel, runs in enumerate((runs_wo, runs_w), 1):
    subplot(2, 1, panel)
    for run in runs:
        plot(run[1], run[10], label=run[0])
    ylabel('Energy change [J]')
    xlim([0, COMPARE_END])
    legend(ncol=4, fontsize=7, framealpha=0, edgecolor='none')
xlabel('Time from first kinetic maximum [s]')
tight_layout()
savefig(folder / f'energy_overlay_{alignment_stamp}.pdf')
savefig(folder / f'energy_overlay_{alignment_stamp}.png', dpi=150)
pause(1e-5)

# Electrical power and all clutch transitions use each controlled run's own shift.
power_w = -log_w['voltage_V'] * log_w['current_A']  # W, electrical input
power_wo = -log_wo['voltage_V'] * log_wo['current_A']  # W, electrical input
power_w[log_w['power_valid'] != 1] = nan
power_wo[log_wo['power_valid'] != 1] = nan
figure(figsize=(6, 5))
for panel, (runs, clock, power) in enumerate(((runs_wo, t_log_wo, power_wo),
                                           (runs_w, t_log_w, power_w)), 1):
    subplot(2, 1, panel)
    for run in runs:
        local_time = clock + run[7] - run[6]  # s, independently aligned clock
        keep = (local_time >= ALIGN_START) & (local_time <= run[1][-1])
        plot(local_time[keep], power[keep], label=run[0])
    ylabel('Electrical power [W]')
    legend(ncol=4, fontsize=7, framealpha=0, edgecolor='none')
    xlim([ALIGN_START, COMPARE_END])
xlabel('Time from first kinetic maximum [s]')
tight_layout()
savefig(folder / f'electric_power_{alignment_stamp}.pdf')

colors = ['b', 'r', 'c', 'm', 'y', 'orange', 'k', 'g']
with PdfPages(folder / f'clutch_timing_all_{alignment_stamp}.pdf') as clutch_pdf:
    for run in runs_w:
        figure(figsize=(6, 4))
        local_time = t_log_w + run[7] - run[6]  # s, this run's aligned clock
        for panel, limits in enumerate(((ALIGN_START, run[1][-1]), (-0.1, 0.7)), 1):
            subplot(2, 1, panel)
            keep = (local_time >= limits[0]) & (local_time <= limits[1])
            for leg in range(1, 9):
                compression = log_w[f'L{leg}_compression'] * SCALE * 1000  # mm, compression
                clutch = log_w[f'clutch{leg}'].astype(int)  # 0/1, clutch command
                starts = flatnonzero(diff(clutch) == 1) + 1  # samples, engagement
                ends = flatnonzero(diff(clutch) == -1) + 1  # samples, release
                starts = starts[keep[starts]]
                ends = ends[keep[ends]]
                plot(local_time[keep], compression[keep], color=colors[leg-1], label=f'{leg}')
                plot(local_time[starts], compression[starts], '^', color=colors[leg-1], markersize=4)
                plot(local_time[ends], compression[ends], 'v', color=colors[leg-1], markersize=4)
            xlim(limits)
            ylabel('Compression length [mm]')
            text(0.97, 0.87, run[0], transform=gca().transAxes, ha='right')
            if panel == 1:
                legend(ncol=8, fontsize=7, framealpha=0, edgecolor='none')
        xlabel('Time from first kinetic maximum [s]')
        tight_layout()
        clutch_pdf.savefig(gcf())
        pause(1e-5)

# Full recordings expose handling intervals and help edit the run windows.
figure(figsize=(10, 5))
for panel, (tm, kc, ts, sc) in enumerate(((t_wo, kinetic_wo, t_log_wo, potential_k_wo),
                                       (t_w, kinetic_w, t_log_w, potential_k_w)), 1):
    subplot(2, 1, panel)
    plot(tm, kc, 'b', label='K')
    plot(ts, sc, 'm', label='S (approximate clock)')
    ylim([0, 0.7])
    ylabel('Energy [J]')
    legend(framealpha=0, edgecolor='none')
xlabel('Recording time [s]')
tight_layout()
savefig(folder / f'energy_recordings_{alignment_stamp}.pdf')

figure(figsize=(6, 4))
subplot(211)
plot(t_w, motion_w[:, 5:8])
ylabel('Position [mm]')
legend(['X', 'Y', 'Z'])
subplot(212)
plot(t_w, motion_w[:, 2:5])
ylabel('Rotation vector [rad]')
legend(['X', 'Y', 'Z'])
xlabel('Recording time [s]')
tight_layout()
savefig(folder / f'mocap_diagnostics_{alignment_stamp}.pdf')

with (folder / f'alignment_{alignment_stamp}.csv').open('w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['run', 'kinetic_peak_s', 'spring_trigger_raw_s',
                     'spring_baseline_J', 'trigger_energy_J', 'threshold_J',
                     'sensor_to_mocap_shift_s', 'manual_trim_s'])
    for runs, clock, springs, coarse in ((runs_w, t_log_w, potential_k_w, SHIFT_W),
                                          (runs_wo, t_log_wo, potential_k_wo, SHIFT_WO)):
        for run in runs:
            trim = run[7] - (run[6] - run[9])  # s, manual adjustment
            writer.writerow([run[0], run[6], run[9] - coarse, run[8],
                             interp(run[9], clock, springs), Energy_trigger,
                             coarse + run[7], trim])
            print(f'{run[0]}: peak={run[6]:.3f} s, baseline={run[8]:.4f} J, '
                  f'sensor shift={coarse + run[7]:+.4f} s')
print(f'Saved 28 aligned attempts and all figures in {folder}; timestamp {alignment_stamp}.')
show()

#
# []
# index = 18
# figure(figsize=(15, 12))
# plot(runs_wo[index][1], runs_wo[index][5], label='Without control')
# # plot(runs_w[index][1], runs_w[index][5], label='With control')
#
# axhline(0, color='k', linestyle='--', linewidth=0.8)
# xlim([0, COMPARE_END])
# ylabel('Energy [J]')
# xlabel('Time [s]')
# legend(framealpha=0, edgecolor='none', fontsize=8)
# tight_layout()

# figure()
# for index in range(len(runs_wo)):
#     pair = (runs_wo[index], runs_w[index]) if index < len(runs_w) else (runs_wo[index],)
#     for panel, run in enumerate(pair, 1):
#         label, tc, kc, gc, sc, ec = run[:6]
#         subplot(len(pair), 1, panel)
#         plot(tc, ec, label='T')
#         ylabel('Energy [J]')
#         xlim([ALIGN_START, tc[-1]])
#         ylim(DETAIL_YLIM)
#     tight_layout()

# for index, run_wo in enumerate(runs_wo):
#     if index in [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17]:
#         pass
#     else:
#     if index in [1, 2, 4, 7, 9]:
#         pass
#     else:
#         if index < len(runs_w):
figure(figsize=(4, 2))
plot(runs_wo[5][1], runs_wo[5][5] - mean(runs_wo[5][5][:60]), 'b')
plot(runs_wo[12][1]+0.5, runs_wo[12][5] - mean(runs_wo[12][5][:60]), 'b')
plot(runs_w[3][1], runs_w[3][5] - mean(runs_w[3][5][:60]), 'r')
plot(runs_w[5][1], runs_w[5][5] - mean(runs_w[5][5][:60]), 'r')
plot(runs_w[6][1]-0.5, runs_w[6][5] - mean(runs_w[6][5][:60]), 'r')
plot(runs_w[8][1], runs_w[8][5] - mean(runs_w[8][5][:60]), 'r')
axhline(0, color='k', linestyle='--', linewidth=0.8)
xlim([0, 1.77])
ylim([-0.18, 0.084])
ylabel('Energy [J]')
xlabel('Time [s]')
legend(framealpha=0, edgecolor='none', fontsize=8)
tight_layout()



import numpy as np
import matplotlib.pyplot as plt
import os

# ==========================================
# Settings
# ==========================================

MANUAL_ALIGNMENT = True

SAVE_FILE = 'manual_alignment.npy'

XLIM = [0, 1.77]
YLIM = [-0.18, 0.084]

# ==========================================
# Define all curves
# ==========================================

curves = [
    (runs_w[3],   'r',  0.0),
    (runs_w[6],   'r', -0.5),
    (runs_w[5],   'r',  0.0),
    (runs_w[8],   'r',  0.0),
    (runs_wo[5],  'b',  0.0),
    (runs_wo[12], 'b',  0.5),
]

X = []
Y = []
colors = []

for run, color, initial_shift in curves:

    X.append(np.asarray(run[1]) + initial_shift)
    Y.append(np.asarray(run[5]) - np.mean(run[5][:60]))
    colors.append(color)

N = len(curves)

# Each row stores [x_shift, y_shift]
offsets = np.zeros((N, 2))

# Load previously saved alignment
if os.path.exists(SAVE_FILE):
    saved_offsets = np.load(SAVE_FILE)

    if saved_offsets.shape == offsets.shape:
        offsets = saved_offsets.copy()

# ==========================================
# Initialize figure
# ==========================================

plt.ion()

fig = plt.figure(figsize=(4, 2))

plt.axhline(0, color='k', linestyle='--', linewidth=0.8)

plt.xlim(XLIM)
plt.ylim(YLIM)

plt.ylabel('Energy [J]')
plt.xlabel('Time [s]')
plt.tight_layout()

lines = []

for i in range(N):

    line, = plt.plot(
        X[i] + offsets[i, 0],
        Y[i] + offsets[i, 1],
        colors[i],
        visible=False
    )

    lines.append(line)

# ==========================================
# Interactive alignment
# ==========================================

if MANUAL_ALIGNMENT:

    current = 1

    mouse_ref = None
    offset_ref = None

    # First curve is always fixed
    lines[0].set_visible(True)

    def update_display():

        for i in range(N):

            lines[i].set_data(
                X[i] + offsets[i, 0],
                Y[i] + offsets[i, 1]
            )

            lines[i].set_visible(i <= current)

            if i == current:
                lines[i].set_alpha(0.65)
                lines[i].set_linewidth(2)
            else:
                lines[i].set_alpha(1.0)
                lines[i].set_linewidth(1.5)

        if current < N:
            plt.title(
                f'Align curve {current + 1}/{N}',
                fontsize=9
            )
        else:
            plt.title('')

        fig.canvas.draw_idle()

    def on_move(event):

        global mouse_ref, offset_ref

        if current >= N:
            return

        if event.inaxes is not lines[0].axes:
            return

        if event.xdata is None or event.ydata is None:
            return

        mouse_now = np.array([
            event.xdata,
            event.ydata
        ])

        # Record the initial mouse position
        if mouse_ref is None:

            mouse_ref = mouse_now.copy()
            offset_ref = offsets[current].copy()

            return

        # Calculate displacement of the mouse
        displacement = mouse_now - mouse_ref

        offsets[current] = offset_ref + displacement

        lines[current].set_data(
            X[current] + offsets[current, 0],
            Y[current] + offsets[current, 1]
        )

        fig.canvas.draw_idle()

    def on_click(event):

        global current, mouse_ref, offset_ref

        if event.inaxes is not lines[0].axes:
            return

        # Left click: confirm current curve
        if event.button == 1 and current < N:

            print(
                f'Curve {current + 1}: '
                f'dx = {offsets[current, 0]:.6f} s, '
                f'dy = {offsets[current, 1]:.6f} J'
            )

            current += 1

            mouse_ref = None
            offset_ref = None

            # Save after every confirmed curve
            np.save(SAVE_FILE, offsets)

            update_display()

            if current == N:

                print('\nAlignment completed!')
                print('Saved to:', SAVE_FILE)
                print(offsets)

        # Right click: return to previous curve
        elif event.button == 3:

            current = max(1, current - 1)

            mouse_ref = None
            offset_ref = None

            update_display()

    fig.canvas.mpl_connect(
        'motion_notify_event', on_move
    )

    fig.canvas.mpl_connect(
        'button_press_event', on_click
    )

    update_display()

# ==========================================
# Reproduce previously aligned figure
# ==========================================

else:

    for line in lines:
        line.set_visible(True)

plot([], [], 'b', label='wo control')
plot([], [], 'r', label='w control')
legend(loc=[0.01, 0.02])
ylim([-0.25, 0.084])
savefig('energy_compare.pdf')
