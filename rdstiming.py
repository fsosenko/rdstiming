#!/usr/bin/env python3
"""
rdstiming -- the timing test for respondent-driven sampling (RDS), and four estimators of a group's share.

This is the analysis of one study described in

    [Authors]. The race to the stop: a timing assumption that respondent-driven sampling needs, what its failure
    costs, and how to test and guard against it. [Under review.]

For one study and one variable with two groups (group A and group B) it gives:

1. The stratified comparison.  This is the test of the timing assumption (the paper's section "The stratified
   comparison: compare like with like by time", and "Statistics and estimators" in its online supplement).
   Each recruit has a delay: the time from the moment the recruiter's codes were issued (the recruiter's finish time)
   to the moment the recruit started the survey.  Recruits are sorted into time slots by the recruiter's finish time,
   and the two groups' delays are compared inside each slot.  Three statistics are given: the difference in mean delay
   (the main one), the difference in the share of delays longer than a day (the "late share"), and a rank statistic.
   P-values come from permuting the group labels of the recruits within time slots.  A recruiter-cluster bootstrap
   gives a 95% interval for the first two.

2. The within-family comparison (the paper's section "A second comparison, within families").  It uses only the
   recruiters with at least one recruit from each group, and compares the two groups' delays among the recruits of the
   same recruiter.  It cannot see slowness that sits with the recruiters.

3. Four estimates of group A's share of the population: the naive share (group A's share of the sample), RDS-II
   (Volz and Heckathorn 2008), RDS-I (Salganik and Heckathorn 2004) and Lu's estimator (Lu 2013, equation 10).
   The data must hold each participant's number of contacts.  Lu's estimator also needs each participant's
   ego-network composition: the share of their contacts who belong to group A.  It is given only if the data have it.
   These are point estimates.  The paper did not study interval estimates, and this module gives none.

Use from Python:

    import rdstiming
    result = rdstiming.analyse("toy_study.csv", group_a="A", composition_col="share_contacts_A")
    print(rdstiming.report(result))

Use from the command line (on Windows: python in place of python3):

    python3 rdstiming.py toy_study.csv --group-a A --composition share_contacts_A

The data: one row per participant, with the columns id, recruiter_id, group, start_datetime, finish_datetime and degree
(the participant's number of contacts), and, for Lu's estimator, a column with the ego-network composition.  Dates and
times are written as 2025-03-03 14:05:10 (year-month-day hours:minutes:seconds), all in one time zone.

Needs Python 3.9 or later, numpy and pandas.
"""
from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pandas as pd

__version__ = "1.1.2"
__all__ = ["analyse", "analyze", "report", "stratified_comparison", "within_family_comparison", "estimators"]

MIN_PER_GROUP = 5        # with fewer recruits than this in either group the stratified comparison is not computed
SMALL_GROUP = 20         # with fewer than about 20 the paper advises reading nothing from the stratified comparison
LEVEL = 0.05             # the level at which the printed report reads the test
_PER_DAY = {"days": 1.0, "hours": 24.0, "minutes": 1440.0, "seconds": 86400.0}
_NS_PER_DAY = 86_400_000_000_000
_MISSING = {"", "nan", "none", "null", "na", "n/a", "<na>", "nat"}
_WHOLE_FLOAT = re.compile(r"^-?\d+\.0+$")
_DAY_OR_MONTH_FIRST = re.compile(r"^(\d{1,2})([/.-])(\d{1,2})\2(\d{4}|\d{2})(?:([ T])(\d{1,2}):(\d{2})(?::(\d{2})(\.\d+)?)?)?$")


# ------------------------------------------------------------------------------------------------ small helpers
def _keys(column):
    """a column as text, and which of its entries are missing.  A whole number written as 12.0 is read as 12, so that
    an identifier matches itself when one column was stored as whole numbers and the other with decimals."""
    values = list(column.tolist()) if hasattr(column, "tolist") else list(column)
    out = np.empty(len(values), dtype=object)
    missing = np.zeros(len(values), dtype=bool)
    for i, v in enumerate(values):
        if v is None or (isinstance(v, float) and v != v):
            out[i] = ""; missing[i] = True
            continue
        if isinstance(v, float) and v.is_integer():
            v = int(v)
        s = str(v).strip()
        if _WHOLE_FLOAT.match(s):
            s = s.split(".")[0]
        if s.lower() in _MISSING:
            out[i] = ""; missing[i] = True
        else:
            out[i] = s
    return out, missing


def _numbers(column, strict=False):
    """a column as numbers, with NaN where an entry is missing.  An entry that is not a number becomes NaN, or, with
    strict, makes the whole answer None (the column does not hold numbers)."""
    keys, missing = _keys(column)
    out = np.full(len(keys), np.nan)
    for i in np.flatnonzero(~missing):
        try:
            out[i] = float(keys[i])
        except ValueError:
            if strict:
                return None
    return out


def _average_ranks_within(values, groups):
    """ranks of the values within each group (1 = smallest); tied values take the average of the ranks they span"""
    values = np.asarray(values, dtype=float)
    groups = np.asarray(groups)
    ranks = np.empty(len(values), dtype=float)
    if not len(values):
        return ranks
    order = np.lexsort((values, groups))
    v, g = values[order], groups[order]
    position = np.arange(len(v))
    new_group = np.r_[True, g[1:] != g[:-1]]
    group_start = np.maximum.accumulate(np.where(new_group, position, 0))
    within = position - group_start + 1.0                              # 1, 2, 3, ... inside each group
    new_tie = new_group | np.r_[True, v[1:] != v[:-1]]
    tie = np.cumsum(new_tie) - 1
    tie_mean = np.bincount(tie, weights=within) / np.bincount(tie)
    ranks[order] = tie_mean[tie]
    return ranks


def _harmonic_mean(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x) & (x > 0)]
    return float(len(x) / np.sum(1.0 / x)) if len(x) else float("nan")


def _slot_stats(delay, in_a, slot, late):
    """the two weighted within-slot differences (group A minus group B): in mean delay and in late share.
    Only slots with recruits of both groups count; the weight of a slot is n_A n_B / (n_A + n_B)."""
    n_a = np.bincount(slot, weights=in_a); n_b = np.bincount(slot, weights=1 - in_a)
    s_a = np.bincount(slot, weights=in_a * delay); s_b = np.bincount(slot, weights=(1 - in_a) * delay)
    l_a = np.bincount(slot, weights=in_a * late); l_b = np.bincount(slot, weights=(1 - in_a) * late)
    both = (n_a > 0) & (n_b > 0)
    if not both.any():
        return float("nan"), float("nan"), 0
    w = n_a[both] * n_b[both] / (n_a[both] + n_b[both])
    mean_diff = float(np.sum(w * (s_a[both] / n_a[both] - s_b[both] / n_b[both])) / w.sum())
    late_diff = float(np.sum(w * (l_a[both] / n_a[both] - l_b[both] / n_b[both])) / w.sum())
    return mean_diff, late_diff, int(both.sum())


def _permute_within(labels, strata, order, rng):
    """the labels, shuffled at random inside each stratum (order = np.argsort(strata, kind="stable"))"""
    shuffled = np.lexsort((rng.random(len(labels)), strata))
    out = np.empty_like(labels)
    out[order] = labels[shuffled]
    return out


# ------------------------------------------------------------------------------------------------ the two comparisons
def stratified_comparison(delay, in_a, recruiter, slot, late_after=1.0, n_perm=4999, n_boot=2000, rng=None):
    """
    The stratified comparison: the test of the timing assumption.

    delay       the delay of each recruit, in days (the recruit's start minus the recruiter's finish)
    in_a        1 if the recruit is in group A, 0 if in group B
    recruiter   an identifier of each recruit's recruiter (the bootstrap draws recruiters, each with all their recruits)
    slot        the time slot of each recruit: any labels; recruits with the same label are compared with each other
    late_after  a delay is "late" if it is longer than this many days (a delay of exactly this length is not late)

    Returns a dictionary.  Differences are group A minus group B, so a positive difference in mean delay means that
    group A's recruits took longer.  Only time slots with recruits of both groups count.  In the mean and late-share
    statistics a slot has the weight n_A n_B / (n_A + n_B); the rank statistic adds up the within-slot rank sums of
    group A with weights 1 / (n + 1).  P-values are two-sided, from n_perm random permutations of the group labels
    within time slots: (number of permutations at least as extreme + 1) / (n_perm + 1).  The 95% intervals are
    percentile intervals from n_boot bootstrap samples in which recruiters are drawn with replacement.
    """
    rng = np.random.default_rng() if rng is None else rng
    delay = np.asarray(delay, dtype=float)
    lab = np.asarray(in_a, dtype=float)
    out = dict(recruits_a=int(lab.sum()), recruits_b=int((1 - lab).sum()), computed=False)
    if lab.sum() < MIN_PER_GROUP or (1 - lab).sum() < MIN_PER_GROUP:
        out["why_not"] = "fewer than %d recruits in one of the groups" % MIN_PER_GROUP
        return out
    _, st = np.unique(np.asarray(slot), return_inverse=True)
    late = (delay > late_after).astype(float)
    obs_mean, obs_late, n_slots = _slot_stats(delay, lab, st, late)
    if not np.isfinite(obs_mean):
        out["why_not"] = "no time slot holds recruits of both groups"
        return out
    # the rank statistic: within-slot rank sums of group A, weights 1 / (n + 1), less what the null expects
    ranks = _average_ranks_within(delay, st)
    n = np.bincount(st).astype(float); n_a = np.bincount(st, weights=lab); n_b = n - n_a
    both = (n_a > 0) & (n_b > 0)
    weight = np.where(both, 1.0 / (n + 1.0), 0.0)[st]
    expected = float(np.sum(np.where(both, n_a / 2.0, 0.0)))
    obs_rank = float(np.sum(weight * ranks * lab) - expected)
    u = np.bincount(st, weights=lab * ranks) - n_a * (n_a + 1) / 2.0
    prob_index = float(np.sum(u[both]) / np.sum((n_a * n_b)[both]))
    # permutation of the group labels within time slots
    order = np.argsort(st, kind="stable")
    c_mean = c_late = c_rank = 0
    for _ in range(int(n_perm)):
        lab_p = _permute_within(lab, st, order, rng)
        m, l, _ = _slot_stats(delay, lab_p, st, late)
        c_mean += abs(m) >= abs(obs_mean) - 1e-12
        c_late += abs(l) >= abs(obs_late) - 1e-12
        c_rank += abs(np.sum(weight * ranks * lab_p) - expected) >= abs(obs_rank) - 1e-9
    p = (lambda c: float((c + 1) / (n_perm + 1))) if n_perm > 0 else (lambda c: None)
    # recruiter-cluster bootstrap: recruiters drawn with replacement, each with all their recruits
    _, ridx = np.unique(np.asarray(recruiter), return_inverse=True)
    n_rec = int(ridx.max()) + 1
    b_mean, b_late = [], []
    for _ in range(int(n_boot)):
        w = np.bincount(rng.integers(0, n_rec, n_rec), minlength=n_rec)[ridx].astype(float)
        na = np.bincount(st, weights=w * lab); nb = np.bincount(st, weights=w * (1 - lab))
        ok = (na > 0) & (nb > 0)
        if not ok.any():
            continue
        sa = np.bincount(st, weights=w * lab * delay); sb = np.bincount(st, weights=w * (1 - lab) * delay)
        la = np.bincount(st, weights=w * lab * late); lb = np.bincount(st, weights=w * (1 - lab) * late)
        cw = na[ok] * nb[ok] / (na[ok] + nb[ok])
        b_mean.append(np.sum(cw * (sa[ok] / na[ok] - sb[ok] / nb[ok])) / cw.sum())
        b_late.append(np.sum(cw * (la[ok] / na[ok] - lb[ok] / nb[ok])) / cw.sum())

    def interval(draws):
        return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))] if len(draws) >= 50 else None

    in_both = both[st]
    out.update(computed=True, slots_with_both_groups=n_slots, slots_in_all=int(len(n)),
               recruits_in_those_slots_a=int(lab[in_both].sum()), recruits_in_those_slots_b=int((1 - lab)[in_both].sum()),
               mean_delay=dict(difference_days=obs_mean, p_value=p(c_mean), interval_95=interval(b_mean)),
               late_share=dict(difference=obs_late, p_value=p(c_late), interval_95=interval(b_late), late_after_days=float(late_after)),
               rank=dict(statistic=obs_rank, p_value=p(c_rank), probability_index=prob_index),
               n_perm=int(n_perm), n_boot=int(n_boot), recruiters=n_rec)
    return out


def within_family_comparison(delay, in_a, recruiter, n_perm=4999, rng=None):
    """
    The within-family comparison.

    A family is a recruiter with at least one recruit from each group.  The statistic is the mean, over families, of
    the difference in mean delay between the family's group A recruits and its group B recruits (A minus B, in days).
    The p-value is two-sided, from n_perm random permutations of the group labels within families.
    Arguments as in stratified_comparison.
    """
    rng = np.random.default_rng() if rng is None else rng
    delay = np.asarray(delay, dtype=float)
    lab = np.asarray(in_a, dtype=float)
    _, fam = np.unique(np.asarray(recruiter), return_inverse=True)
    n_a = np.bincount(fam, weights=lab); n_b = np.bincount(fam, weights=1 - lab)
    mixed = (n_a > 0) & (n_b > 0)
    out = dict(mixed_families=int(mixed.sum()), computed=False)
    if not mixed.any():
        out["why_not"] = "no recruiter has recruits from both groups"
        return out
    keep = mixed[fam]
    d, g = delay[keep], lab[keep]
    _, f = np.unique(fam[keep], return_inverse=True)

    def statistic(labels):
        na = np.bincount(f, weights=labels); nb = np.bincount(f, weights=1 - labels)
        return float(np.mean(np.bincount(f, weights=labels * d) / na - np.bincount(f, weights=(1 - labels) * d) / nb))

    obs = statistic(g)
    order = np.argsort(f, kind="stable")
    count = 0
    for _ in range(int(n_perm)):
        count += abs(statistic(_permute_within(g, f, order, rng))) >= abs(obs) - 1e-12
    out.update(computed=True, recruits_in_mixed_families=int(keep.sum()), pairs=int(np.sum(n_a[mixed] * n_b[mixed])),
               mean_delay=dict(difference_days=obs, p_value=float((count + 1) / (n_perm + 1)) if n_perm > 0 else None),
               n_perm=int(n_perm))
    return out


# ------------------------------------------------------------------------------------------------ the estimators
def estimators(in_a, degree, recruiter_index=None, share_contacts_a=None):
    """
    Four estimates of group A's share of the population.

    in_a              for every participant: 1 if in group A, 0 if in group B, NaN if unknown
    degree            for every participant: the number of contacts (NaN if unknown)
    recruiter_index   the position of the participant's recruiter in these arrays, or -1 if there is none; needed for RDS-I
    share_contacts_a  the share (0 to 1) of the participant's contacts who are in group A; needed for Lu's estimator

    naive   group A's share of the sample.
    rds2    the inverse-degree-weighted share (Volz and Heckathorn 2008).
    rds1    S_BA D_B / (S_BA D_B + S_AB D_A), where S_XY is the proportion of the recruits of group X's recruiters who
            are in group Y, and D_X is the harmonic mean of the numbers of contacts of the sampled members of group X
            (Salganik and Heckathorn 2004).
    lu      s_BA D_B / (s_BA D_B + s_AB D_A), where s_XY is the mean, over the sampled members of group X, of the share
            of their contacts who are in group Y (Lu 2013, equation 10).
    An estimate that cannot be computed is None.  "used" gives the number of participants behind each estimate.
    """
    g = np.asarray(in_a, dtype=float)
    known = np.isfinite(g)
    out = dict(naive=None, rds2=None, rds1=None, lu=None, used={})
    if not known.any():
        return out
    a = known & (g == 1); b = known & (g == 0)
    out["naive"] = float(a.sum() / known.sum()); out["used"]["naive"] = int(known.sum())
    if degree is None:
        raise ValueError("the participants' numbers of contacts are needed")
    deg = np.asarray(degree, dtype=float)
    has_deg = np.isfinite(deg) & (deg > 0)
    d_a, d_b = _harmonic_mean(deg[a & has_deg]), _harmonic_mean(deg[b & has_deg])
    out["harmonic_mean_degree"] = dict(a=d_a if np.isfinite(d_a) else None, b=d_b if np.isfinite(d_b) else None)
    use = known & has_deg
    if use.any():
        out["rds2"] = float(np.sum(1.0 / deg[use & a]) / np.sum(1.0 / deg[use])); out["used"]["rds2"] = int(use.sum())
    if not (np.isfinite(d_a) and np.isfinite(d_b)):
        return out
    if recruiter_index is not None:
        r = np.asarray(recruiter_index, dtype=np.int64)
        has_rec = r >= 0
        recruiter_group = np.full(len(g), np.nan)
        recruiter_group[has_rec] = g[r[has_rec]]
        from_a = known & (recruiter_group == 1); from_b = known & (recruiter_group == 0)
        if from_a.any() and from_b.any():
            s_ab = float(np.mean(g[from_a] == 0)); s_ba = float(np.mean(g[from_b] == 1))
            out["recruitment_proportions"] = dict(b_to_a=s_ba, a_to_b=s_ab, recruits_of_a=int(from_a.sum()), recruits_of_b=int(from_b.sum()))
            if s_ba + s_ab > 0:
                out["rds1"] = float(s_ba * d_b / (s_ba * d_b + s_ab * d_a)); out["used"]["rds1"] = int(from_a.sum() + from_b.sum())
    if share_contacts_a is not None:
        c = np.asarray(share_contacts_a, dtype=float)
        has_c = np.isfinite(c)
        if (a & has_c).any() and (b & has_c).any():
            s_ab = float(np.mean(1.0 - c[a & has_c])); s_ba = float(np.mean(c[b & has_c]))
            out["ego_network_proportions"] = dict(b_to_a=s_ba, a_to_b=s_ab)
            if s_ba * d_b + s_ab * d_a > 0:
                out["lu"] = float(s_ba * d_b / (s_ba * d_b + s_ab * d_a)); out["used"]["lu"] = int((known & has_c).sum())
    return out


# ------------------------------------------------------------------------------------------------ one study
def _read_times(start, finish, time_unit, dayfirst, names):
    """
    The two time columns.  Numbers are taken as they are, in the stated unit, and returned in days.  Anything else is
    read as dates and times; these are returned as whole nanoseconds from the midnight before the earliest one, so
    that days and six-hour blocks follow the clock and no rounding enters the delays.  Times that carry a time zone give
    the delays in true time and the blocks by the clock as it is written.  -> dict
    """
    is_stamp = pd.api.types.is_datetime64_any_dtype
    s_num = None if is_stamp(start) else _numbers(start, strict=True)
    f_num = None if is_stamp(finish) else _numbers(finish, strict=True)
    if s_num is not None and f_num is not None:
        k = _PER_DAY[time_unit]
        return dict(kind="numbers, in " + time_unit, exact=False, start=s_num / k, finish=f_num / k)

    note = []

    def as_stamps(col, name):
        if is_stamp(col):
            s = pd.Series(col).reset_index(drop=True)
        else:
            keys, missing = _keys(col)
            text = pd.Series([None if m else k for k, m in zip(keys, missing)], dtype=object)
            # dates such as 03/04/2025 can be read two ways: they are read in the one way that dayfirst states, strictly
            m = _DAY_OR_MONTH_FIRST.match(keys[~missing][0]) if (~missing).any() else None
            fmt = None
            if m:
                fmt = ("%d{0}%m{0}" if dayfirst else "%m{0}%d{0}").format(m.group(2)) + ("%Y" if len(m.group(4)) == 4 else "%y")
                if m.group(5):
                    fmt += m.group(5) + "%H:%M" + (":%S" if m.group(8) else "") + (".%f" if m.group(9) else "")
            try:
                s = pd.to_datetime(text, format=fmt) if fmt else pd.to_datetime(text, dayfirst=dayfirst)
            except Exception as err:
                why = str(err).split("\n")[0].split(". You might")[0]
                raise ValueError("the column %r could not be read as numbers or as dates and times (%s). Write every time "
                                 "stamp in one format, for example 2025-03-03 14:05:10. If the dates are written with the day "
                                 "first, as in 31/03/2025, set dayfirst." % (name, why)) from None
            if m and not note:
                note.append("The dates are written like %s. They were read with the %s first. If that is wrong, %s dayfirst."
                            % (re.split("[ T]", keys[~missing][0])[0], "day" if dayfirst else "month", "do not set" if dayfirst else "set"))
        if not is_stamp(s):
            raise ValueError("the column %r could not be read as numbers or as dates and times. Write every time stamp in "
                             "one format, for example 2025-03-03 14:05:10, and all in the same time zone." % name)
        zone = getattr(s.dt, "tz", None) is not None
        true = s.dt.tz_convert("UTC").dt.tz_localize(None) if zone else s    # for the delays: right across a change of the clocks
        if zone:
            s = s.dt.tz_localize(None)                                  # for the time slots: the clock time as it is written
        return s, true, zone

    (s, s_true, s_zone), (f, f_true, f_zone) = as_stamps(start, names[0]), as_stamps(finish, names[1])
    if s_zone != f_zone:
        raise ValueError("the column %r carries a time zone and the column %r does not. Give both with a time zone, or both "
                         "without." % ((names[0], names[1]) if s_zone else (names[1], names[0])))
    if s_zone:
        note.append("The times carry a time zone. The delays are counted in true time, so they are right across a change of the "
                    "clocks. The time slots follow the clock as it is written.")
    if not s.notna().any() or not f.notna().any():
        raise ValueError("the column %r holds no time stamp" % (names[0] if not s.notna().any() else names[1]))
    origin = min(s.min(), f.min()).normalize()

    def ns(x):
        valid = x.notna().to_numpy()
        whole = (x - origin).to_numpy().astype("timedelta64[ns]").astype(np.int64)
        return np.where(valid, whole, 0), valid

    s_ns, s_ok = ns(s_true); f_ns, f_ok = ns(f_true); f_clock = ns(f)[0]
    return dict(kind="dates and times", exact=True, origin=origin, start_ns=s_ns, start_ok=s_ok, finish_ns=f_ns, finish_ok=f_ok, finish_clock_ns=f_clock, note=note)


def analyse(data, group_a, id_col="id", recruiter_col="recruiter_id", group_col="group", start_col="start_datetime",
            finish_col="finish_datetime", degree_col="degree", composition_col=None, composition_refers_to="A", slot_hours=6.0,
            late_after_days=1.0, n_perm=4999, n_boot=2000, seed=1, time_unit="days", dayfirst=False, sep=","):
    """
    The two comparisons and the four estimators for one study.

    data                   a pandas DataFrame with one row per participant, or the path of a CSV file
    group_a                the value of the group column that marks group A, the group whose share is estimated.
                           Every other value is group B, so a variable with more than two values is analysed as one
                           group against all the others together.
    id_col, recruiter_col  the columns with the participant's identifier and with the identifier of their recruiter
                           (empty for a seed)
    group_col              the column with the participant's group
    start_col, finish_col  the columns with the date and time at which the participant started the survey and
                           finished it, written as 2025-03-03 14:05:10 (year-month-day hours:minutes:seconds), all in
                           one time zone.  If the clocks changed during the study, give the times with their time zone (a
                           DataFrame can hold them) or in UTC: otherwise a delay across the change is one hour out.
                           The recruiter's finish is taken as the time their codes were issued.  Numbers
                           are also read: days counted from the midnight before the study began (see time_unit).  If a
                           study has one time stamp per participant, give the same column for both.
    degree_col             the column with the participant's number of contacts, a number greater than zero.  Every
                           participant must have one: data in which a participant has none are refused.
    composition_col        the column with the participant's ego-network composition, as a share between 0 and 1
                           (optional)
    composition_refers_to  "A": the share of the participant's contacts who are in group A (the default);
                           "own": the share who are in the participant's own group
    slot_hours             the width of a time slot in hours: 6 (the default), or 24 for whole days.  With dates and
                           times the slots follow the clock: with 6 hours they are 00:00-06:00, 06:00-12:00 and so on.
                           A recruiter who finishes exactly on the boundary between two slots goes to the later one.
    late_after_days        a delay is late if it is longer than this (default: one day)
    n_perm, n_boot         the number of permutations for the p-values and of bootstrap samples for the intervals
    seed                   the seed of the random numbers, so that a run can be repeated exactly
    time_unit              "days", "hours", "minutes" or "seconds", if the times are numbers
    dayfirst               True if dates are written with the day first (03/04/2025 is 3 April)
    sep                    the character between the columns of the CSV file (default: a comma)

    Returns a dictionary with the keys "sample", "delays", "stratified", "within_family", "estimators", "notes" and
    "settings".  report(result) turns it into text.
    """
    if isinstance(data, pd.DataFrame):
        df = data.reset_index(drop=True)
    else:
        df = pd.read_csv(data, dtype=str, keep_default_na=False, sep=sep, encoding="utf-8-sig")
        df.columns = [str(c).strip() for c in df.columns]
    if not degree_col:
        raise ValueError("degree_col is needed: the column with the participant's number of contacts")
    for col in [id_col, recruiter_col, group_col, start_col, finish_col, degree_col] + ([composition_col] if composition_col else []):
        if col not in df.columns:
            hint = ""
            if len(df.columns) == 1 and not isinstance(data, pd.DataFrame):
                other = [c for c in (";", "\t", "|") if c in str(df.columns[0])]
                hint = " The file seems to have another character between its columns; give it with sep" + ("=%r." % other[0] if other else ".")
            raise ValueError("the data have no column called %r (the columns are: %s).%s" % (col, ", ".join(map(str, df.columns)), hint))
    if composition_refers_to not in ("A", "own"):
        raise ValueError('composition_refers_to must be "A" or "own"')
    if time_unit not in _PER_DAY:
        raise ValueError("time_unit must be one of: " + ", ".join(_PER_DAY))
    if not slot_hours > 0:
        raise ValueError("slot_hours must be greater than zero")
    n_perm, n_boot = int(n_perm), int(n_boot)
    notes = []
    n = len(df)

    # ---- who recruited whom
    ids, id_missing = _keys(df[id_col])
    if id_missing.any():
        raise ValueError("%d participants have no identifier" % int(id_missing.sum()))
    position = {}
    for i, v in enumerate(ids):
        if v in position:
            raise ValueError("the identifiers are not unique (%r occurs more than once)" % v)
        position[v] = i
    rec, rec_missing = _keys(df[recruiter_col])
    rec_idx = np.array([-1 if rec_missing[i] else position.get(rec[i], -2) for i in range(n)], dtype=np.int64)
    if (rec_idx == np.arange(n)).any():
        raise ValueError("%d participants are given as their own recruiter" % int((rec_idx == np.arange(n)).sum()))
    not_in_data = int((rec_idx == -2).sum())
    if not_in_data and not (rec_idx >= 0).any():
        raise ValueError("no recruiter identifier in %r matches an identifier in %r; check that the two columns hold "
                         "the same kind of identifier" % (recruiter_col, id_col))
    if not_in_data:
        notes.append("%d participants name a recruiter who is not in the data. They have no delay, and they are left out "
                     "of the two comparisons and of the recruitment proportions of RDS-I." % not_in_data)

    # ---- the groups
    labels, g_missing = _keys(df[group_col])
    key_a = _keys([group_a])[0][0]
    no_group = int(g_missing.sum())
    why = ""                                # for a refusal: a group whose name is read as missing looks like no group at all
    if no_group:
        why = (" %d cell%s of the column %r %s read as missing: a cell is read as missing if it is empty or holds NA, N/A, "
               "NaN, NaT, None, NULL or <NA>, in capitals or not. If one of these words is the name of a group, give the "
               "group another name in the data." % (no_group, "" if no_group == 1 else "s", group_col, "was" if no_group == 1 else "were"))
    if not (labels[~g_missing] == key_a).any():
        found = sorted(set(labels[~g_missing]))
        raise ValueError("no participant has the group %r (%s).%s"
                         % (group_a, "the values found are: " + ", ".join(found[:10]) if found else "no value was found", why))
    in_a = np.where(g_missing, np.nan, (labels == key_a).astype(float))
    others = sorted(set(labels[~g_missing]) - {key_a})
    if not others:
        raise ValueError("every participant with a group is in group %r; two groups are needed.%s" % (group_a, why))
    if len(others) > 1:
        notes.append("The group column has %d values. Group B is everyone who is not %r: %s."
                     % (len(others) + 1, key_a, ", ".join(others[:10]) + (" and others" if len(others) > 10 else "")))
    if no_group:
        note = ("1 participant has no group. This participant is left out of the two comparisons and of the four estimates."
                if no_group == 1 else
                "%d participants have no group. They are left out of the two comparisons and of the four estimates." % no_group)
        has_rec = rec_idx >= 0
        kept = int((has_rec & ~g_missing & g_missing[np.where(has_rec, rec_idx, 0)]).sum())
        if kept == 1:
            note += (" 1 recruit who has a group, but whose recruiter has none, stays in the two comparisons: a delay needs the "
                     "recruiter's finish time and not the recruiter's group. This recruit is left out of the recruitment "
                     "proportions of RDS-I, which need the recruiter's group.")
        elif kept:
            note += (" %d recruits who have a group, but whose recruiter has none, stay in the two comparisons: a delay needs "
                     "the recruiter's finish time and not the recruiter's group. They are left out of the recruitment "
                     "proportions of RDS-I, which need the recruiter's group." % kept)
        notes.append(note)

    # ---- the numbers of contacts: every participant needs one
    deg = _numbers(df[degree_col])
    no_deg = ~(np.isfinite(deg) & (deg > 0))
    if no_deg.all():
        raise ValueError("the column %r holds no number of contacts greater than zero" % (degree_col,))
    if no_deg.any():
        k = int(no_deg.sum())
        raise ValueError("every participant needs a number of contacts greater than zero in the column %r. %d participant%s %s "
                         "none (an empty cell, a cell that is not a number, zero or a negative number): %s%s."
                         % (degree_col, k, "" if k == 1 else "s", "has" if k == 1 else "have",
                            ", ".join(str(v) for v in ids[no_deg][:10]), "" if k <= 10 else " and %d more" % (k - 10)))

    # ---- the delays and the time slots
    times = _read_times(df[start_col], df[finish_col], time_unit, dayfirst, (start_col, finish_col))
    notes += times.get("note", [])
    is_recruit = rec_idx >= 0
    r = np.where(is_recruit, rec_idx, 0)
    if times["exact"]:
        has_times = is_recruit & times["start_ok"] & times["finish_ok"][r]
        delay = (times["start_ns"] - times["finish_ns"][r]) / _NS_PER_DAY
        slot_ns = int(round(float(slot_hours) * 3_600_000_000_000))
        slot = times["finish_clock_ns"][r] // slot_ns
        slot_start = lambda k: str(times["origin"] + pd.Timedelta(int(k) * slot_ns, unit="ns"))
    else:
        has_times = is_recruit & np.isfinite(times["start"]) & np.isfinite(times["finish"][r])
        delay = times["start"] - times["finish"][r]
        with np.errstate(invalid="ignore"):
            slot = np.where(has_times, np.floor(times["finish"][r] * 24.0 / float(slot_hours) + 1e-9), 0).astype(np.int64)
        slot_start = lambda k: float(k * float(slot_hours) / 24.0)
    with_group = is_recruit & np.isfinite(in_a)
    no_time = int((with_group & ~has_times).sum())
    if no_time:
        notes.append("%d recruits have no delay, because their start time or their recruiter's finish time is missing. "
                     "They are left out of the two comparisons." % no_time)
    usable = with_group & has_times
    negative = usable & (delay < 0)
    if negative.any():
        notes.append("%d recruits started before their recruiter finished. They are left out of the two comparisons. "
                     "Check the time stamps and the time zones." % int(negative.sum()))
    usable &= ~negative
    d, ga, rr, sl = delay[usable], in_a[usable], rec_idx[usable], slot[usable]
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(int(seed)).spawn(2)]

    def describe(x):
        if not len(x):
            return dict(recruits=0)
        return dict(recruits=int(len(x)), mean_days=float(np.mean(x)), median_days=float(np.median(x)),
                    late_share=float(np.mean(x > late_after_days)))

    stratified = stratified_comparison(d, ga, rr, sl, late_after_days, n_perm, n_boot, streams[0])
    stratified["slot_hours"] = float(slot_hours)
    table = []
    for k in np.unique(sl):
        m = sl == k
        xa, xb = d[m & (ga == 1)], d[m & (ga == 0)]
        table.append(dict(slot_start=slot_start(k), recruits_a=int(len(xa)), recruits_b=int(len(xb)),
                          mean_delay_a=float(np.mean(xa)) if len(xa) else None, mean_delay_b=float(np.mean(xb)) if len(xb) else None,
                          late_share_a=float(np.mean(xa > late_after_days)) if len(xa) else None,
                          late_share_b=float(np.mean(xb > late_after_days)) if len(xb) else None))
    stratified["slots"] = table
    if stratified["computed"] and min(stratified["recruits_a"], stratified["recruits_b"]) < SMALL_GROUP:
        notes.append("One group has fewer than %d recruits. For so small a group the paper advises reading nothing from "
                     "the stratified comparison." % SMALL_GROUP)
    result = dict(
        sample=dict(participants=int(n), group_a=int(np.sum(in_a == 1)), group_b=int(np.sum(in_a == 0)),
                    seeds=int((rec_idx == -1).sum()), recruits=int((rec_idx != -1).sum()), recruits_with_a_delay=int(usable.sum()),
                    recruiters_of_those=int(len(np.unique(rr))), group_col=str(group_col), group_a_label=str(key_a), times=times["kind"]),
        delays=dict(group_a=describe(d[ga == 1]), group_b=describe(d[ga == 0]), late_after_days=float(late_after_days)),
        stratified=stratified,
        within_family=within_family_comparison(d, ga, rr, n_perm, streams[1]),
        notes=notes,
        settings=dict(seed=int(seed), slot_hours=float(slot_hours), late_after_days=float(late_after_days), n_perm=n_perm,
                      n_boot=n_boot, version=__version__))

    # ---- the estimators
    comp = None
    if composition_col:
        comp = _numbers(df[composition_col])
        seen = comp[np.isfinite(comp)]
        if len(seen) and (seen.max() > 1.0 or seen.min() < 0.0):
            raise ValueError("the composition column must hold shares between 0 and 1 (it holds values from %g to %g)" % (seen.min(), seen.max()))
        if composition_refers_to == "own":
            comp = np.where(in_a == 1, comp, 1.0 - comp)                # as the share of contacts who are in group A
        missing = int((np.isfinite(in_a) & ~np.isfinite(comp)).sum())
        if missing:
            notes.append("%d participants have no ego-network composition. They are left out of the two proportions of "
                         "Lu's estimator." % missing)
    else:
        notes.append("No column with the ego-network composition was given, so Lu's estimator is not computed.")
    result["estimators"] = estimators(in_a, deg, rec_idx, comp)
    return result


analyze = analyse


# ------------------------------------------------------------------------------------------------ the report
def report(result):
    """the result of analyse() as plain text"""
    s, st, wf, es = result["sample"], result["stratified"], result["within_family"], result["estimators"]
    pc = lambda x: "not computed" if x is None else "%.1f%%" % (100 * x)
    pv = lambda x: "p not computed" if x is None else "p = %.4f" % x
    L = []
    L.append("THE STUDY")
    L.append("  %d participants: %d in group A (%s = %s) and %d in group B. %d seeds and %d recruits."
             % (s["participants"], s["group_a"], s["group_col"], s["group_a_label"], s["group_b"], s["seeds"], s["recruits"]))
    L.append("  %d recruits have a delay: the time from their recruiter's finish to their own start."
             % s["recruits_with_a_delay"])
    L.append("  The times were read as %s." % s["times"])
    cut = result["delays"]["late_after_days"]
    longer = "a day" if cut == 1 else "%g days" % cut
    for name, key in (("A", "group_a"), ("B", "group_b")):
        x = result["delays"][key]
        if x["recruits"]:
            L.append("  Group %s: %d recruits, mean delay %.2f days, median %.2f days, %.0f%% longer than %s."
                     % (name, x["recruits"], x["mean_days"], x["median_days"], 100 * x["late_share"], longer))
    L.append("  These plain figures describe the study. They are not a test: they mix a group's speed with the times")
    L.append("  at which its codes went out.")
    L.append("")
    L.append("1. THE STRATIFIED COMPARISON (the test of the timing assumption)")
    if not st["computed"]:
        L.append("  Not computed: %s." % st["why_not"])
    else:
        m, l, r = st["mean_delay"], st["late_share"], st["rank"]
        L.append("  Time slots of %g hours, by the recruiter's finish time. %d of %d slots hold recruits of both groups"
                 % (st["slot_hours"], st["slots_with_both_groups"], st["slots_in_all"]))
        L.append("  (%d from group A and %d from group B). Differences are group A minus group B."
                 % (st["recruits_in_those_slots_a"], st["recruits_in_those_slots_b"]))
        L.append("  Mean delay:  %+.3f days  (%s; %s)" % (m["difference_days"], pv(m["p_value"]),
                 "no interval" if m["interval_95"] is None else "95%% interval %+.3f to %+.3f" % tuple(m["interval_95"])))
        L.append("  Late share (delays longer than %s):  %+.1f points  (%s; %s)" % (longer, 100 * l["difference"], pv(l["p_value"]),
                 "no interval" if l["interval_95"] is None else "95%% interval %+.1f to %+.1f" % (100 * l["interval_95"][0], 100 * l["interval_95"][1])))
        L.append("  Ranks:  in %.1f%% of the pairs of a group A recruit and a group B recruit in the same slot, the"
                 % (100 * r["probability_index"]))
        L.append("          group A recruit took longer (a tie counts as half a pair).")
        L.append("          Rank statistic of the paper, which weights the slots: %s" % pv(r["p_value"]))
        if m["p_value"] is not None and m["p_value"] < LEVEL:
            L.append("  Reading: the test on the mean delay rejects at the 5%% level. Group %s's recruits arrived later than"
                     % ("A" if m["difference_days"] > 0 else "B"))
            L.append("  the other group's by more than chance would explain: the timing assumption failed. The test does")
            L.append("  not say how much this changed the sample, nor why the group was slow.")
        elif m["p_value"] is not None:
            L.append("  Reading: no difference detected in the mean delay at the 5% level. That is not the same as no")
            L.append("  difference. The interval shows how large a difference the data still allow.")
    L.append("")
    L.append("2. THE WITHIN-FAMILY COMPARISON")
    if not wf["computed"]:
        L.append("  Not computed: %s." % wf["why_not"])
    else:
        m = wf["mean_delay"]
        L.append("  %d recruiters have recruits from both groups (%d recruits)." % (wf["mixed_families"], wf["recruits_in_mixed_families"]))
        L.append("  Mean delay within these families, group A minus group B:  %+.3f days  (%s)" % (m["difference_days"], pv(m["p_value"])))
        L.append("  This comparison sees only differences between the recruits of the same recruiter. It cannot see")
        L.append("  slowness that sits with the recruiters.")
    L.append("")
    L.append("3. ESTIMATES OF GROUP A'S SHARE OF THE POPULATION")
    L.append("  Naive share (share of the sample):  %s" % pc(es["naive"]))
    L.append("  RDS-II:                             %s" % pc(es["rds2"]))
    L.append("  RDS-I:                              %s" % pc(es["rds1"]))
    L.append("  Lu's estimator:                     %s" % pc(es["lu"]))
    if result["notes"]:
        L.append("")
        L.append("NOTES")
        L += ["  - " + x for x in result["notes"]]
    L.append("")
    L.append("Settings: %d permutations, %d bootstrap samples, seed %d, rdstiming %s."
             % (result["settings"]["n_perm"], result["settings"]["n_boot"], result["settings"]["seed"], result["settings"]["version"]))
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description="The timing test for respondent-driven sampling, and four estimators of a group's share.")
    ap.add_argument("csv", help="a CSV file with one row per participant")
    ap.add_argument("--group-a", required=True, help="the value of the group column that marks group A; every other value is group B")
    ap.add_argument("--id", default="id", help="column with the participant's identifier (default: id)")
    ap.add_argument("--recruiter", default="recruiter_id", help="column with the recruiter's identifier, empty for a seed (default: recruiter_id)")
    ap.add_argument("--group", default="group", help="column with the group (default: group)")
    ap.add_argument("--start", default="start_datetime", help="column with the date and time at which the participant started the survey (default: start_datetime)")
    ap.add_argument("--finish", default="finish_datetime", help="column with the date and time at which the participant finished the survey (default: finish_datetime)")
    ap.add_argument("--degree", default="degree", help="column with the participant's number of contacts (default: degree)")
    ap.add_argument("--composition", default=None, help="column with the share of contacts who are in group A, from 0 to 1")
    ap.add_argument("--composition-refers-to", default="A", choices=["A", "own"], help="whose share the composition column gives (default: A)")
    ap.add_argument("--slot-hours", type=float, default=6.0, help="width of a time slot in hours (default: 6; 24 for whole days)")
    ap.add_argument("--late-after-days", type=float, default=1.0, help="a delay is late if longer than this (default: 1)")
    ap.add_argument("--n-perm", type=int, default=4999, help="permutations (default: 4999)")
    ap.add_argument("--n-boot", type=int, default=2000, help="bootstrap samples (default: 2000)")
    ap.add_argument("--seed", type=int, default=1, help="seed of the random numbers (default: 1)")
    ap.add_argument("--time-unit", default="days", choices=list(_PER_DAY), help="unit of the times if they are numbers (default: days)")
    ap.add_argument("--dayfirst", action="store_true", help="dates are written with the day first")
    ap.add_argument("--sep", default=",", help="the character between the columns of the file (default: a comma)")
    ap.add_argument("--json", default=None, metavar="FILE", help="also write the full result to this file")
    ap.add_argument("--slots-csv", default=None, metavar="FILE", help="also write the table of delays by time slot to this file")
    a = ap.parse_args(argv)
    result = analyse(a.csv, group_a=a.group_a, id_col=a.id, recruiter_col=a.recruiter, group_col=a.group, start_col=a.start,
                     finish_col=a.finish, degree_col=a.degree, composition_col=a.composition,
                     composition_refers_to=a.composition_refers_to, slot_hours=a.slot_hours, late_after_days=a.late_after_days,
                     n_perm=a.n_perm, n_boot=a.n_boot, seed=a.seed, time_unit=a.time_unit, dayfirst=a.dayfirst, sep=a.sep)
    print(report(result))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=1)
    if a.slots_csv:
        pd.DataFrame(result["stratified"]["slots"]).to_csv(a.slots_csv, index=False)


if __name__ == "__main__":
    main()
