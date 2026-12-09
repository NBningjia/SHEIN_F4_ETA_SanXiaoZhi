"""Convert arrival distributions to promises using historical service risk."""

import numpy as np

from utils.config import CATEGORIES, DAY, MIN_CHANNEL_SUPPORT
from utils.network import Q90, Q97


def raw_promise(quantiles):
    return np.maximum(quantiles[:, Q90], quantiles[:, Q97] - 24)


def product_limit(values, event, weight):
    """Weighted Kaplan–Meier distribution, with events before censoring at ties."""
    order = np.lexsort((~event, values))
    values, event, weight = values[order], event[order], weight[order]
    risk = np.cumsum(weight[::-1])[::-1]
    cdf = 1 - np.cumprod(1 - event * np.minimum(1., weight / risk))
    return values, cdf


def km_quantiles(values, event, weight, probabilities):
    values, cdf = product_limit(values, event, weight)
    index = np.searchsorted(cdf, probabilities, side="left")
    return np.where(index < len(values), values[np.minimum(index, len(values) - 1)], np.nan)


def km_cdf(values, event, weight, points):
    values, cdf = product_limit(values, event, weight)
    return np.r_[0., cdf][np.searchsorted(values, points, side="right")]


def empirical_quantile(values, probability):
    per_thousand = round(probability * 1000)
    index = (per_thousand * len(values) + 999) // 1000 - 1
    return float(np.partition(values, index)[index])


def group_adjustment(group, event, residual, weight, query, probabilities=(.900, .970),
                     *, parent=None, prior_n=200, minimum=30, censor=True):
    adjustment = np.zeros(len(query)) if parent is None else parent.copy()
    for key in np.unique(query):
        history = group == key
        signed = history & event
        support = np.count_nonzero(signed)
        if support < minimum:
            continue
        if censor:
            estimates = km_quantiles(residual[history], event[history], weight[history], probabilities)
        else:
            estimates = [empirical_quantile(residual[signed], p) for p in probabilities]
        if not np.all(np.isfinite(estimates)):
            continue
        selected = query == key
        delta = max(estimates[0], estimates[1] - 24)
        pull = support / (support + prior_n)
        adjustment[selected] = delta if parent is None else pull * delta + (1 - pull) * parent[selected]
    return adjustment


def mix_keys(categories, elapsed):
    carrier = categories[:, 0]
    mode = categories[:, CATEGORIES.index("mode_category")]
    wait_band = np.searchsorted([2, 24], elapsed)
    return ((carrier * 100 + mode) * 4 + wait_band).astype("int32")


def issue_flow(train, cutoff):
    issue, pay = train["issue_time"], train["pay_time"]
    rows = (issue >= cutoff - 9 * DAY) & (issue < cutoff) & (issue >= pay)
    categories = train["cat"][rows]
    elapsed = (issue[rows] - pay[rows]) / 3600
    return categories, elapsed


def mix_weights(categories, elapsed, recent, reference, reference_wait):
    carrier, reference_carrier = categories[:, 0], reference[:, 0]
    keys, reference_keys = mix_keys(categories, elapsed), mix_keys(reference, reference_wait)
    size = int(max(keys.max(), reference_keys.max())) + 1
    sample = np.bincount(keys, weights=recent, minlength=size)
    counts = np.bincount(reference_keys, minlength=size)
    carrier_size = int(max(carrier.max(), reference_carrier.max())) + 1
    sample_g = np.bincount(carrier, weights=recent, minlength=carrier_size)
    ref_g = np.bincount(reference_carrier, minlength=carrier_size)
    ratio = (counts[keys] + 100) / (sample[keys] + 50)
    ratio /= (ref_g[carrier] + 100) / (sample_g[carrier] + 50)
    return recent * np.clip(ratio, .33, 3.), ref_g / len(reference_carrier)


def carrier_buffers(carrier, query, residual, event, weight, age_hours, center, shares):
    """Select reserves against three historical payment weeks per carrier."""
    buffers = center.copy()
    details = {}
    for key in np.unique(query):
        history, target = carrier == key, query == key
        n = np.count_nonzero(event[history])
        if n < 350:
            continue
        share = shares[key] if key < len(shares) else 0.
        # The per-carrier penalty is independent of parcel volume.
        risk_scale = 1 - np.sqrt(share)
        on_goal = .905 + .008 * risk_scale
        severe_goal = .974 + .014 * risk_scale
        local_center = float(np.median(center[target]))
        q = km_quantiles(residual[history], event[history], weight[history], (on_goal, severe_goal))
        reserve = max(q[0], q[1] - 24) if np.all(np.isfinite(q)) else local_center
        candidates = np.unique(np.r_[np.arange(-36., 85., 3.) + local_center, reserve])
        points = np.r_[candidates, candidates + 24]
        overall = km_cdf(residual[history], event[history], weight[history], points)
        scenario_loss = np.zeros(len(candidates))
        for (lo, hi), week_weight in zip(((11, 18), (18, 25), (25, 32)), (.45, .35, .20)):
            block = history & (age_hours / 24 >= lo) & (age_hours / 24 < hi)
            count = np.count_nonzero(event[block])
            if count:
                pull = count / (count + 700)
                distribution = pull * km_cdf(residual[block], event[block], weight[block], points) + (1 - pull) * overall
            else:
                distribution = overall
            on, plus24 = np.split(distribution, 2)
            scenario_loss += week_weight * 500 * (np.maximum(0, on_goal - on) + np.maximum(0, severe_goal - plus24))
        choice = int(np.argmin(share * candidates + scenario_loss))
        buffers[target] = candidates[choice]
        details[f"LSP_{key:04d}"] = {
            "signed": n,
            "prior_share": share,
            "on_time_target": on_goal,
            "severe_limit": 1 - severe_goal,
            "reserve_hours": reserve,
            "buffer_hours": float(candidates[choice]),
        }
    return buffers, details


def cold_floors(cal, categories, elapsed, promise, event, recent, observed, channel_support, cities):
    support = channel_support[categories[:, 1]]
    cold_route = (categories[:, 1] > 0) & (support < MIN_CHANNEL_SUPPORT)
    cold_city = (categories[:, 3] > 0) & ~np.isin(categories[:, 3], cities)
    result = promise.copy()
    cal_wait = (cal["issue_time"] - cal["pay_time"]) / 3600
    remaining = np.where(event, cal["y"] - cal_wait, (observed - cal["issue_time"]) / 3600)
    cats = cal["cat"]
    global_code = np.zeros(len(cats), dtype="int32")
    for name, mask, probabilities in (("city", cold_city, (.90, .977)), ("route", cold_route, (.91, .990))):
        if not mask.any():
            continue
        subset = categories[mask]
        global_floor = group_adjustment(global_code, event, remaining, recent,
                                        np.zeros(len(subset), dtype="int32"), probabilities)
        carrier_floor = group_adjustment(cats[:, 0], event, remaining, recent, subset[:, 0], probabilities,
                                         parent=global_floor, prior_n=400, minimum=400)
        if name == "route":
            keys, target = mix_keys(cats, cal_wait), mix_keys(subset, elapsed[mask])
        else:
            keys = cats[:, 0] * 10000 + cats[:, 2]
            target = subset[:, 0] * 10000 + subset[:, 2]
        floor = group_adjustment(keys, event, remaining, recent, target, probabilities,
                                 parent=carrier_floor, prior_n=1200, minimum=800)
        result[mask] = np.maximum(result[mask], elapsed[mask] + floor)
    return result, {
        "new_channel": (categories[:, 1] > 0) & (support == 0),
        "low_support_channel": cold_route,
        "new_city": cold_city,
    }


def calibrate(train, fold, categories, elapsed, raw, cal_quantiles):
    cal = {key: train[key][fold.calibration] for key in ("cat", "pay_time", "issue_time", "sign_time", "y")}
    event = cal["sign_time"] < fold.observed
    cal_wait = (cal["issue_time"] - cal["pay_time"]) / 3600
    known = np.where(event, cal["y"], (fold.observed - cal["pay_time"]) / 3600)
    residual = known - raw_promise(cal_quantiles)
    recent = np.exp2(-((fold.cutoff - cal["pay_time"]) / DAY - 11) / 14)
    flow, flow_wait = issue_flow(train, fold.cutoff)
    weighted, shares = mix_weights(cal["cat"], cal_wait, recent, flow, flow_wait)
    carrier, query = cal["cat"][:, 0], categories[:, 0]
    global_group = np.zeros(len(carrier), dtype="int32")
    single = np.zeros(1, dtype="int32")
    signed = group_adjustment(global_group, event, residual, np.ones(len(carrier)), single, censor=False)
    global_shift = group_adjustment(global_group, event, residual, recent, single, (.905, .974),
                                    parent=signed, prior_n=0)
    center = group_adjustment(carrier, event, residual, weighted, query, (.905, .974),
                              parent=np.full(len(categories), global_shift[0]))
    age_hours = (fold.cutoff - cal["pay_time"]) / 3600
    buffers, detail = carrier_buffers(carrier, query, residual, event, weighted, age_hours, center, shares)
    promise = np.maximum(elapsed + .01, raw + buffers)
    fit_channels = train["cat"][fold.fit, 1]
    support = np.bincount(fit_channels, minlength=int(categories[:, 1].max()) + 1)
    cities = np.unique(train["cat"][fold.fit, 3])
    hours, groups = cold_floors(cal, categories, elapsed, promise, event, recent, fold.observed, support, cities)
    return hours, groups, {
        "signed": int(event.sum()),
        "buffers": detail,
        "cold_floor_changed": int(np.count_nonzero(hours > promise)),
        "cold_floor_mean_hours": float(np.mean(hours - promise)),
    }
