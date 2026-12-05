"""Timed Up and Go (CDC STEADI) from body landmarks.

The test: sit in a chair, stand up, walk 3 m (10 ft) at a normal pace, turn, walk back, sit down. CDC STEADI:
**12 seconds or more suggests a higher risk of falling.** Clinicians also watch for slow or tentative pace,
short strides, shuffling, little arm swing, loss of balance and turning "en bloc" (the whole body at once, in many small steps).

Everything here uses body-relative signals, so it still works when the camera pans:
  - sitting vs standing: knee angle (about 90° seated, 165°+ standing)
  - turns: the nose switching sides relative to the shoulders
  - steps: the left and right ankles overtaking each other
  - balance: how much the trunk leans and wobbles while walking
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter

CDC_CUTOFF = 12.0
L_SH, R_SH, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK, NOSE, L_WR, R_WR = 11, 12, 23, 24, 25, 26, 27, 28, 0, 15, 16


def _angle(a, b, c):
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def knee_angle(L: np.ndarray) -> np.ndarray:
    """(T,33,4) -> (T,) mean knee angle of the legs that are visible."""
    xy, vis = L[..., :2], L[..., 3]
    left = _angle(xy[:, L_HIP], xy[:, L_KNEE], xy[:, L_ANK])
    right = _angle(xy[:, R_HIP], xy[:, R_KNEE], xy[:, R_ANK])
    wl = np.clip(vis[:, [L_HIP, L_KNEE, L_ANK]].min(1), 0.05, 1)
    wr = np.clip(vis[:, [R_HIP, R_KNEE, R_ANK]].min(1), 0.05, 1)
    return (left * wl + right * wr) / (wl + wr)


def clean(L: np.ndarray) -> np.ndarray:
    """Blank out frames where pose estimation clearly failed (upside-down body, implausible size, joints not visible)."""
    L = L.astype(float).copy()
    ht = L[:, [L_ANK, R_ANK], 1].mean(1) - L[:, [L_SH, R_SH], 1].mean(1)
    med = np.nanmedian(ht[ht > 0]) if (ht > 0).any() else np.nan
    vis = np.nan_to_num(L[:, [L_SH, R_SH, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK], 3]).mean(1)
    bad = ~(ht > 0.5 * med) | (ht > 1.8 * med) | (vis < 0.3)
    L[bad, :, :3] = np.nan
    return L


def _fill(x: np.ndarray) -> np.ndarray:
    x = x.astype(float).copy()
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return np.nan_to_num(x)
    x[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), x[ok])
    return x


def _smooth(x: np.ndarray, fps: float, win_s: float = 0.6) -> np.ndarray:
    x = median_filter(_fill(x), size=max(3, int(fps * 0.3) | 1))
    w = max(5, int(fps * win_s) | 1)
    return savgol_filter(x, w, 2) if len(x) > w else x


def analyze(L: np.ndarray, t: np.ndarray, fps: float) -> dict:
    t = np.asarray(t, float)
    L = clean(L)
    knee = _smooth(knee_angle(L), fps)
    lo, hi = np.percentile(knee, 10), np.percentile(knee, 90)
    s = (knee - lo) / max(hi - lo, 1e-6)  # 0 = seated, 1 = fully upright (relative, so camera angle matters less)
    up = np.flatnonzero(s > 0.75)
    res = {"t": t, "knee": knee, "upright": s, "valid": False, "seated_deg": float(lo), "standing_deg": float(hi)}
    if hi - lo < 18 or len(up) == 0 or s[: max(1, int(fps * .3))].mean() > 0.5:
        res["problem"] = "Couldn't see a clear sit → stand → sit. Film from the side, whole body in view, starting seated."
        return res
    first_up, last_up = up[0], up[-1]
    pre = np.flatnonzero(s[:first_up] < 0.25)
    post = np.flatnonzero(s[last_up:] < 0.25)
    if len(pre) == 0 or len(post) == 0:
        res["problem"] = "The video needs to start and end with the person seated."
        return res
    i0, i1 = pre[-1], last_up + post[0]
    while i0 > 0 and s[i0 - 1] < s[i0] - 0.005:  # back up to where the rise actually begins
        i0 -= 1
    while i1 < len(s) - 1 and s[i1 + 1] < s[i1] - 0.005:  # and forward to where sitting down finishes
        i1 += 1
    res.update(valid=True, i_start=int(i0), i_stand=int(first_up), i_lastup=int(last_up), i_end=int(i1),
               tug_s=float(t[i1] - t[i0]), rise_s=float(t[first_up] - t[i0]), sit_s=float(t[i1] - t[last_up]),
               walk_s=float(t[last_up] - t[first_up]))
    seg = slice(first_up, last_up + 1)
    xy = L[..., :2]
    height = np.nanmedian(np.linalg.norm(xy[seg, [L_SH, R_SH]].mean(1) - xy[seg, [L_ANK, R_ANK]].mean(1), axis=-1))
    # facing direction: nose left or right of the shoulders; a sign flip = a turn
    face = _smooth(xy[:, NOSE, 0] - xy[:, [L_SH, R_SH], 0].mean(1), fps, 0.8) / max(height, 1)
    flips = [i for i in range(first_up + 1, i1 + 1) if np.sign(face[i]) != np.sign(face[i - 1]) and abs(face[i]) < 0.2]
    res["turns_at"] = [float(t[i]) for i in flips]
    # steps: ankles overtaking each other (sign changes of left-right horizontal separation)
    sep = _smooth(xy[:, L_ANK, 0] - xy[:, R_ANK, 0], fps, 0.3) / max(height, 1)
    cross = [i for i in range(first_up + 1, last_up + 1) if np.sign(sep[i]) != np.sign(sep[i - 1])]
    cross = [c for k, c in enumerate(cross) if k == 0 or t[c] - t[cross[k - 1]] > 0.25]  # debounce
    turn_t = np.array(res["turns_at"] + [t[last_up]])
    straight = [c for c in cross if np.abs(turn_t - t[c]).min() > 1.0]  # step timing only on straight walking, not turns
    st = np.array([b - a for a, b in zip(t[straight][:-1], t[straight][1:]) if b - a < 1.5])
    shoulder_w = np.nanmedian(np.abs(xy[seg, L_SH, 0] - xy[seg, R_SH, 0]))
    res["side_view"] = bool(shoulder_w / max(height, 1) < 0.16)  # filmed side-on: ankles overtake each other visibly
    res.update(steps=len(cross), cadence=float(len(cross) / max(res["walk_s"], 1e-6) * 60),
               step_cv=float(st.std() / st.mean()) if len(st) > 2 else float("nan"),
               stride_amp=float(np.nanpercentile(np.abs(sep[seg]), 90)))
    # trunk: lean from vertical, and its wobble while walking
    trunk = xy[:, [L_SH, R_SH]].mean(1) - xy[:, [L_HIP, R_HIP]].mean(1)
    lean = np.degrees(np.arctan2(np.abs(trunk[:, 0]), -trunk[:, 1]))
    res.update(lean_deg=float(np.nanmedian(lean[seg])), sway_deg=float(np.nanstd(_fill(lean[seg]) - _smooth(lean[seg], fps, 1.5))))
    # arm swing: wrists moving relative to hips
    arm = (xy[:, [L_WR, R_WR], 0] - xy[:, [L_HIP, R_HIP], 0].mean(1, keepdims=True)) / max(height, 1)
    res["arm_swing"] = float(np.nanmean([np.nanpercentile(arm[seg, k], 90) - np.nanpercentile(arm[seg, k], 10) for k in range(2)]))
    res["flags"] = flags(res)
    return res


def flags(r: dict) -> list[tuple[str, str, str]]:
    """(level, title, detail). Thresholds are deliberately conservative screening cues, not diagnoses."""
    out = []
    if r["tug_s"] >= CDC_CUTOFF:
        out.append(("high", f"TUG {r['tug_s']:.1f} s ≥ 12 s", "CDC STEADI: people who take 12 seconds or longer are at higher risk of falling."))
    else:
        out.append(("ok", f"TUG {r['tug_s']:.1f} s < 12 s", "Under the CDC STEADI cut-off."))
    if r["rise_s"] > 2.5:
        out.append(("watch", f"Slow to stand ({r['rise_s']:.1f} s)", "Difficulty rising from a chair can point to leg weakness."))
    if not r.get("side_view", True):
        out.append(("info", "Step timing not scored", "Filmed at an angle, so steps can't be counted reliably. Film from the side for gait details."))
    elif r["cadence"] < 80 and r["steps"] >= 4:
        out.append(("watch", f"Slow cadence ({r['cadence']:.0f} steps/min)", "A slow, tentative pace is one of the STEADI observations."))
    if r.get("side_view", True) and r["step_cv"] == r["step_cv"] and r["step_cv"] > 0.25:
        out.append(("watch", f"Irregular steps (variation {r['step_cv']:.0%})", "Uneven step timing is linked with falls in older adults."))
    if r["sway_deg"] > 4:
        out.append(("watch", f"Trunk wobble {r['sway_deg']:.1f}°", "The upper body sways more than usual while walking."))
    if r["lean_deg"] > 20:
        out.append(("watch", f"Forward lean {r['lean_deg']:.0f}°", "Walking bent forward shifts balance ahead of the feet."))
    if r["arm_swing"] < 0.05:
        out.append(("watch", "Little arm swing", "Reduced arm swing is one of the STEADI observations."))
    return out


def synthetic(tug: float = 10.0, fps: float = 15.0, wobble: float = 0.0, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A simulated side-view landmark track (for tests and the method page): sit, rise, walk, turn, walk back, sit."""
    rng = np.random.default_rng(seed)
    pad = 1.5
    n = int((tug + 2 * pad) * fps)
    t = np.arange(n) / fps
    rise, sit = 1.4, 1.6
    walk = tug - rise - sit
    L = np.zeros((n, 33, 4))
    L[..., 3] = 0.95
    for k, tt in enumerate(t):
        x = tt - pad
        if x < 0 or x > tug:
            u = 0.0
        elif x < rise:
            u = x / rise
        elif x > tug - sit:
            u = (tug - x) / sit
        else:
            u = 1.0
        knee_deg = 90 + 80 * u
        walking = rise <= x <= tug - sit
        phase = (x - rise) / walk if walking else (0 if x < rise else 1)
        direction = 1 if phase < 0.5 else -1
        cx = 300 + 600 * (phase if phase < .5 else 1 - phase) * 2 / 2
        ankle_y, shank = 600.0, 120.0
        th = np.radians(180 - knee_deg)
        knee = np.array([cx, ankle_y - shank])
        hip = knee + np.array([-direction * 120 * np.sin(th), -120 * np.cos(th)])
        lean = np.radians(8 + wobble * np.sin(tt * 7) * (1 if walking else 0)) * direction
        sh = hip + np.array([180 * np.sin(lean), -180 * np.cos(lean)])
        stride = 45 * np.sin(2 * np.pi * 0.9 * (x - rise)) if walking else 0
        L[k, [L_ANK, R_ANK]] = [[cx + stride, ankle_y, 0, .95], [cx - stride, ankle_y, 0, .95]]
        L[k, [L_KNEE, R_KNEE], :2] = knee + [[stride / 2, 0], [-stride / 2, 0]]
        L[k, [L_HIP, R_HIP], :2] = hip
        L[k, [L_SH, R_SH], :2] = sh
        L[k, NOSE, :2] = sh + [direction * 25, -40]
        L[k, [L_WR, R_WR], :2] = hip + [[-stride * .6, 20], [stride * .6, 20]]
        L[k, :, :2] += rng.normal(0, 1.5, (33, 2))
    return L, t
