#!/usr/bin/env python3
"""
test_rdstiming.py -- checks of rdstiming.py.  Run:  python test_rdstiming.py     (or: pytest test_rdstiming.py)

1. A small study worked out by hand: every statistic must equal the value in the comments, and the permutation
   p-values must agree with the complete list of permutations.
2. The same study written with dates and times instead of numbers must give the same statistics.
3. The bootstrap draws recruiters, each with all their recruits.
4. The four estimators on a study of eight people, worked out by hand.
5. How the function deals with awkward data.
6. The toy study: the figures printed in the README.
"""
import itertools
import os

import numpy as np
import pandas as pd

import rdstiming as rt

HERE = os.path.dirname(os.path.abspath(__file__))


def small_study():
    """Seven seeds (all in group B) and fourteen recruits.  Times are days.  Time slots of one day.

    recruiter (finish)   slot   recruits: group, delay
    R1 (0.5)             0      A 2.0    B 0.5    B 0.5
    R3 (0.75)            0      A 1.0    B 1.5                  a delay of exactly one day is not late
    R2 (1.5)             1      A 0.25   B 0.5    B 0.75
    R4 (2.25)            2      B 3.0                           a slot with group B only: it does not count
    R5 (3.0)             3      A 0.125  B 0.25                 a finish exactly on a boundary goes to the later slot
    R6 (3.5)             3      A 0.25   B 0.25                 three delays tied across the two groups
    R7 (5.5)             5      A 0.5                           a slot with group A only: it does not count
    """
    rows = [("R1", "", "B", 0.0, 0.5), ("R2", "", "B", 0.0, 1.5), ("R3", "", "B", 0.0, 0.75),
            ("R4", "", "B", 0.0, 2.25), ("R5", "", "B", 0.0, 3.0), ("R6", "", "B", 0.0, 3.5), ("R7", "", "B", 0.0, 5.5)]
    finish = {r[0]: r[4] for r in rows}
    recruits = [("a1", "R1", "A", 2.0), ("b1", "R1", "B", 0.5), ("b2", "R1", "B", 0.5), ("a2", "R3", "A", 1.0), ("b3", "R3", "B", 1.5),
                ("a3", "R2", "A", 0.25), ("b4", "R2", "B", 0.5), ("b5", "R2", "B", 0.75), ("b6", "R4", "B", 3.0),
                ("a4", "R5", "A", 0.125), ("a5", "R6", "A", 0.25), ("b7", "R5", "B", 0.25), ("b8", "R6", "B", 0.25), ("a6", "R7", "A", 0.5)]
    for name, rec, grp, delay in recruits:
        rows.append((name, rec, grp, finish[rec] + delay, finish[rec] + delay + 0.01))
    return pd.DataFrame(rows, columns=["id", "recruiter_id", "group", "start_datetime", "finish_datetime"]).assign(degree=3)


def all_arrangements(labels, strata):
    """every way of dealing the labels out again within each stratum, each once"""
    labels = np.asarray(labels); strata = np.asarray(strata)
    per = []
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        k = int(labels[idx].sum())
        per.append([(idx, chosen) for chosen in itertools.combinations(range(len(idx)), k)])
    for combo in itertools.product(*per):
        lab = np.zeros(len(labels))
        for idx, chosen in combo:
            lab[idx[list(chosen)]] = 1.0
        yield lab


def test_small_study_by_hand():
    res = rt.analyse(small_study(), group_a="A", slot_hours=24, n_perm=19999, n_boot=400, seed=3)
    st = res["stratified"]
    assert res["sample"]["participants"] == 21 and res["sample"]["seeds"] == 7 and res["sample"]["recruits_with_a_delay"] == 14
    assert (st["recruits_a"], st["recruits_b"]) == (6, 8)
    assert (st["slots_with_both_groups"], st["slots_in_all"]) == (3, 5)
    assert (st["recruits_in_those_slots_a"], st["recruits_in_those_slots_b"]) == (5, 7)
    # slot 0: means 1.5 and 5/6, weight 2*3/5;  slot 1: 0.25 and 0.625, weight 1*2/3;  slot 3: 0.1875 and 0.25, weight 2*2/4
    # (6/5 * 2/3 - 2/3 * 3/8 - 1 * 1/16) / (6/5 + 2/3 + 1) = (39/80) / (43/15)
    assert abs(st["mean_delay"]["difference_days"] - 117 / 688) < 1e-12
    # late shares: slot 0: 1/2 and 1/3;  slots 1 and 3: none late:  (6/5 * 1/6) / (43/15)
    assert abs(st["late_share"]["difference"] - 3 / 43) < 1e-12
    # ranks of group A: 3 and 5 of five in slot 0;  1 of three in slot 1;  1 and 3 (the three tied delays share ranks 2, 3, 4)
    # of four in slot 3:  8/6 + 1/4 + 4/5, less the null's (2 + 1 + 2) / 2
    assert abs(st["rank"]["statistic"] + 7 / 60) < 1e-12
    # pairs in which the group A recruit took longer: 5 of 6 in slot 0, none of 2 in slot 1, two halves of 4 in slot 3
    assert abs(st["rank"]["probability_index"] - 6 / 12) < 1e-12
    # the p-values against the complete list of the 10 * 3 * 1 * 6 = 180 arrangements
    data = small_study()
    rec = data[data.recruiter_id != ""]
    finish = dict(zip(data.id, data.finish_datetime))
    delay = np.array([s - finish[r] for s, r in zip(rec.start_datetime, rec.recruiter_id)])
    lab = (rec.group == "A").to_numpy(dtype=float)
    slot = np.array([int(np.floor(finish[r])) for r in rec.recruiter_id])
    _, sl = np.unique(slot, return_inverse=True)
    late = (delay > 1.0).astype(float)
    obs = rt._slot_stats(delay, lab, sl, late)
    every = [rt._slot_stats(delay, x, sl, late) for x in all_arrangements(lab, sl)]
    assert len(every) == 180
    exact_mean = np.mean([abs(m) >= abs(obs[0]) - 1e-12 for m, _, _ in every])
    exact_late = np.mean([abs(l) >= abs(obs[1]) - 1e-12 for _, l, _ in every])
    assert abs(st["mean_delay"]["p_value"] - exact_mean) < 0.015, (st["mean_delay"]["p_value"], exact_mean)
    assert abs(st["late_share"]["p_value"] - exact_late) < 0.015, (st["late_share"]["p_value"], exact_late)
    # the within-family mean: families R1, R3, R2, R5, R6 with differences 1.5, -0.5, -0.375, -0.125, 0
    wf = res["within_family"]
    assert wf["mixed_families"] == 5 and wf["recruits_in_mixed_families"] == 12 and wf["pairs"] == 7
    assert abs(wf["mean_delay"]["difference_days"] - 0.1) < 1e-12
    keep = ~np.isin(rec.recruiter_id.to_numpy(), ["R4", "R7"])
    _, fam = np.unique(rec.recruiter_id.to_numpy()[keep], return_inverse=True)
    d, g = delay[keep], lab[keep]

    def family_mean(x):
        return np.mean([d[(fam == f) & (x == 1)].mean() - d[(fam == f) & (x == 0)].mean() for f in np.unique(fam)])

    every = [family_mean(x) for x in all_arrangements(g, fam)]
    assert len(every) == 72
    exact = np.mean([abs(v) >= 0.1 - 1e-12 for v in every])
    assert abs(wf["mean_delay"]["p_value"] - exact) < 0.015, (wf["mean_delay"]["p_value"], exact)
    # the slot table
    table = st["slots"]
    assert [(x["recruits_a"], x["recruits_b"]) for x in table] == [(2, 3), (1, 2), (0, 1), (2, 2), (1, 0)]
    assert table[0]["slot_start"] == 0.0 and table[3]["slot_start"] == 3.0 and table[4]["slot_start"] == 5.0
    assert table[2]["mean_delay_a"] is None and table[4]["mean_delay_b"] is None and abs(table[3]["mean_delay_a"] - 0.1875) < 1e-12


def test_dates_and_numbers_agree():
    data = small_study()
    as_numbers = rt.analyse(data, group_a="A", slot_hours=24, n_perm=199, n_boot=100, seed=3)
    stamped = data.copy()
    origin = pd.Timestamp("2025-03-03 00:00:00")
    for col in ("start_datetime", "finish_datetime"):
        stamped[col] = [(origin + pd.Timedelta(seconds=round(86400 * t))).strftime("%Y-%m-%d %H:%M:%S") for t in data[col]]
    as_dates = rt.analyse(stamped, group_a="A", slot_hours=24, n_perm=199, n_boot=100, seed=3)
    for key in ("mean_delay", "late_share", "rank"):
        assert as_dates["stratified"][key] == as_numbers["stratified"][key], key
    assert as_dates["within_family"]["mean_delay"] == as_numbers["within_family"]["mean_delay"]
    assert as_dates["stratified"]["slots"][3]["slot_start"] == "2025-03-06 00:00:00"
    # six-hour slots follow the clock: R5 finished at midnight exactly, R6 at noon
    six = rt.analyse(stamped, group_a="A", slot_hours=6, n_perm=0, n_boot=0)
    starts = [x["slot_start"] for x in six["stratified"]["slots"]]
    assert "2025-03-06 00:00:00" in starts and "2025-03-06 12:00:00" in starts
    assert six["stratified"]["mean_delay"]["p_value"] is None and six["stratified"]["mean_delay"]["interval_95"] is None
    # a column of time stamps (not text) is read in the same way
    typed = stamped.copy()
    typed["start_datetime"] = pd.to_datetime(typed["start_datetime"]); typed["finish_datetime"] = pd.to_datetime(typed["finish_datetime"])
    assert rt.analyse(typed, group_a="A", slot_hours=24, n_perm=199, n_boot=100, seed=3)["stratified"]["mean_delay"] == as_dates["stratified"]["mean_delay"]


def test_bootstrap_draws_recruiters():
    """Thirty recruiters finish in one time slot.  Each has one group A recruit and one group B recruit, and the group A
    recruit always takes half a day longer.  A bootstrap that draws recruiters, each with both recruits, gives a
    difference of exactly half a day in every sample, so the interval has no width.  A bootstrap that drew recruits one
    by one would give an interval with some width, because the recruiters differ."""
    rows = []
    for k in range(30):
        rows.append(("R%d" % k, "", "B", 0.0, 0.25))
        rows.append(("a%d" % k, "R%d" % k, "A", 0.25 + 0.125 * k + 0.5, 9.0))
        rows.append(("b%d" % k, "R%d" % k, "B", 0.25 + 0.125 * k, 9.0))
    data = pd.DataFrame(rows, columns=["id", "recruiter_id", "group", "start_datetime", "finish_datetime"]).assign(degree=2)
    res = rt.analyse(data, group_a="A", slot_hours=24, n_perm=99, n_boot=300, seed=2)
    low, high = res["stratified"]["mean_delay"]["interval_95"]
    assert abs(res["stratified"]["mean_delay"]["difference_days"] - 0.5) < 1e-12
    assert abs(low - 0.5) < 1e-9 and abs(high - 0.5) < 1e-9, (low, high)
    assert abs(res["within_family"]["mean_delay"]["difference_days"] - 0.5) < 1e-12 and res["within_family"]["mixed_families"] == 30


def eight_people():
    """   id  recruiter  group  contacts  share of contacts in A
          s1  -          B      4         0.25
          s2  -          A      2         0.5
          p3  s1         A      4         0.5
          p4  s1         B      2         0.0
          p5  s2         B      4         0.5
          p6  p3         A      1         1.0
          p7  p3         A      2         0.5
          p8  p5         A      4         0.25                                                                    """
    rows = [("s1", "", "B", 4, 0.25), ("s2", "", "A", 2, 0.5), ("p3", "s1", "A", 4, 0.5), ("p4", "s1", "B", 2, 0.0),
            ("p5", "s2", "B", 4, 0.5), ("p6", "p3", "A", 1, 1.0), ("p7", "p3", "A", 2, 0.5), ("p8", "p5", "A", 4, 0.25)]
    df = pd.DataFrame(rows, columns=["id", "recruiter_id", "group", "degree", "share_contacts_A"])
    df["start_datetime"] = np.arange(8) * 0.5; df["finish_datetime"] = df["start_datetime"] + 0.01
    return df


def test_estimators_by_hand():
    e = rt.analyse(eight_people(), group_a="A", composition_col="share_contacts_A", n_perm=0, n_boot=0)["estimators"]
    assert abs(e["naive"] - 5 / 8) < 1e-12
    # sums of 1/contacts: group A 0.5 + 0.25 + 1 + 0.5 + 0.25 = 2.5, group B 0.25 + 0.5 + 0.25 = 1
    assert abs(e["rds2"] - 2.5 / 3.5) < 1e-12
    assert abs(e["harmonic_mean_degree"]["a"] - 2.0) < 1e-12 and abs(e["harmonic_mean_degree"]["b"] - 3.0) < 1e-12
    # recruits of group B's recruiters: p3 A, p4 B, p8 A -> 2/3 in A;  of group A's recruiters: p5 B, p6 A, p7 A -> 1/3 in B
    assert abs(e["recruitment_proportions"]["b_to_a"] - 2 / 3) < 1e-12 and abs(e["recruitment_proportions"]["a_to_b"] - 1 / 3) < 1e-12
    assert abs(e["rds1"] - (2 / 3 * 3) / (2 / 3 * 3 + 1 / 3 * 2)) < 1e-12                       # 0.75
    # mean share of contacts in the other group: group B 0.25, group A (0.5 + 0.5 + 0 + 0.5 + 0.75) / 5 = 0.45
    assert abs(e["ego_network_proportions"]["b_to_a"] - 0.25) < 1e-12 and abs(e["ego_network_proportions"]["a_to_b"] - 0.45) < 1e-12
    assert abs(e["lu"] - (0.25 * 3) / (0.25 * 3 + 0.45 * 2)) < 1e-12                           # 0.4545...
    # the same composition given as the share of contacts in the participant's own group
    own = eight_people()
    own["share_own"] = [s if g == "A" else 1 - s for s, g in zip(own.share_contacts_A, own.group)]
    e2 = rt.analyse(own, group_a="A", composition_col="share_own", composition_refers_to="own", n_perm=0, n_boot=0)["estimators"]
    assert abs(e2["lu"] - e["lu"]) < 1e-12
    # without the composition there is no Lu's estimator, and a note says so
    r3 = rt.analyse(eight_people(), group_a="A", n_perm=0, n_boot=0)
    assert r3["estimators"]["lu"] is None and abs(r3["estimators"]["rds1"] - 0.75) < 1e-12 and any("Lu's estimator is not computed" in x for x in r3["notes"])
    # the column with the numbers of contacts may have another name
    e4 = rt.analyse(eight_people().rename(columns={"degree": "contacts"}), group_a="A", degree_col="contacts", composition_col="share_contacts_A", n_perm=0, n_boot=0)["estimators"]
    assert e4 == e
    # every participant needs a number of contacts: an empty cell, a zero and a negative number are each refused, and the message
    # names the participant
    for value in (np.nan, 0, -4):
        gap = eight_people(); gap["degree"] = gap["degree"].astype(float); gap.loc[gap.id == "p4", "degree"] = value
        try:
            rt.analyse(gap, group_a="A", n_perm=0, n_boot=0)
            raise AssertionError("accepted a participant whose number of contacts is %r" % value)
        except ValueError as err:
            assert "every participant needs a number of contacts" in str(err) and "1 participant has none" in str(err) and "p4" in str(err), str(err)
    # the numbers of contacts are needed: no column, an empty column and no column name are refused in plain words
    for bad, kw, word in ((eight_people().drop(columns="degree"), {}, "no column called 'degree'"),
                          (eight_people().assign(degree=""), {}, "holds no number of contacts"),
                          (eight_people().assign(degree=0), {}, "holds no number of contacts"),
                          (eight_people(), dict(degree_col=None), "degree_col is needed")):
        try:
            rt.analyse(bad, group_a="A", n_perm=0, n_boot=0, **kw)
            raise AssertionError("accepted: " + word)
        except ValueError as err:
            assert word in str(err), (word, str(err))
    try:
        rt.estimators([1, 0, 1], None)
        raise AssertionError("estimators() accepted no numbers of contacts")
    except ValueError:
        pass


def test_awkward_data():
    base = small_study()
    ref = rt.analyse(base, group_a="A", slot_hours=24, n_perm=99, n_boot=60, seed=1)
    # identifiers stored as numbers, with the recruiter column as decimals (12.0) because of its empty cells
    code = {v: i + 101 for i, v in enumerate(base.id)}
    numbered = base.copy()
    numbered["id"] = [code[v] for v in base.id]
    numbered["recruiter_id"] = [float(code[v]) if v else np.nan for v in base.recruiter_id]
    numbered["group"] = [1 if g == "A" else 0 for g in base.group]
    res = rt.analyse(numbered, group_a=1, slot_hours=24, n_perm=99, n_boot=60, seed=1)
    assert res["stratified"]["mean_delay"] == ref["stratified"]["mean_delay"]
    # the order of the rows does not matter to the statistics
    shuffled = base.sample(frac=1.0, random_state=4)
    res = rt.analyse(shuffled, group_a="A", slot_hours=24, n_perm=0, n_boot=0)
    assert abs(res["stratified"]["mean_delay"]["difference_days"] - 117 / 688) < 1e-12
    assert abs(res["within_family"]["mean_delay"]["difference_days"] - 0.1) < 1e-12
    # hours instead of days
    hours = base.copy(); hours["start_datetime"] *= 24; hours["finish_datetime"] *= 24
    res = rt.analyse(hours, group_a="A", slot_hours=24, time_unit="hours", n_perm=0, n_boot=0)
    assert abs(res["stratified"]["mean_delay"]["difference_days"] - 117 / 688) < 1e-9
    # a recruit with no group, one with no start time, one who starts before the recruiter finished, one whose recruiter is not in the data
    odd = pd.concat([base, pd.DataFrame([("x1", "R1", "", 1.0, 1.1), ("x2", "R1", "A", np.nan, np.nan), ("x3", "R6", "B", 3.0, 3.1),
                                         ("x4", "R9", "A", 1.0, 1.1)], columns=base.columns[:5]).assign(degree=3)], ignore_index=True)
    res = rt.analyse(odd, group_a="A", slot_hours=24, n_perm=0, n_boot=0)
    assert abs(res["stratified"]["mean_delay"]["difference_days"] - 117 / 688) < 1e-12
    assert res["sample"]["recruits_with_a_delay"] == 14 and len(res["notes"]) >= 4
    assert res["sample"]["seeds"] == 7 and res["sample"]["recruits"] == 18
    # a third group is counted with group B, and a note says so
    three = base.copy(); three.loc[three.id == "b8", "group"] = "C"
    res = rt.analyse(three, group_a="A", slot_hours=24, n_perm=0, n_boot=0)
    assert abs(res["stratified"]["mean_delay"]["difference_days"] - 117 / 688) < 1e-12 and any("everyone who is not" in x for x in res["notes"])
    # five recruits in a group are enough for the test; with four there is no test, and the reason is given
    five = base[base.id != "a6"]
    assert rt.analyse(five, group_a="A", slot_hours=24, n_perm=99, n_boot=60)["stratified"]["recruits_a"] == 5
    assert rt.analyse(five, group_a="A", slot_hours=24, n_perm=99, n_boot=60)["stratified"]["computed"]
    four = base[~base.id.isin(["a6", "a5"])]
    res = rt.analyse(four, group_a="A", slot_hours=24, n_perm=99, n_boot=60)
    assert not res["stratified"]["computed"] and "fewer than 5" in res["stratified"]["why_not"]
    assert "Not computed" in rt.report(res)
    # mistakes in the data are refused in plain words
    for bad, word in ((pd.concat([base, base.iloc[[0]]]), "not unique"), (base.rename(columns={"group": "grp"}), "no column"),
                      (base.assign(group="A"), "two groups"), (base.assign(recruiter_id=["zz"] * len(base)), "matches"),
                      (base.rename(columns={"start_datetime": "start_time"}), "no column called 'start_datetime'")):
        try:
            rt.analyse(bad, group_a="A")
            raise AssertionError("accepted: " + word)
        except ValueError as err:
            assert word in str(err), (word, str(err))


def test_missing_group():
    """a participant with no group: out of the comparisons and of the estimates, still used as a recruiter"""
    full = rt.analyse(eight_people(), group_a="A", composition_col="share_contacts_A", n_perm=0, n_boot=0)
    assert full["sample"]["recruits_with_a_delay"] == 6 and not any("no group" in x for x in full["notes"])
    # p3 (recruit of s1, recruiter of p6 and p7) has no group, written in three of the ways that are read as missing
    for blank in ("", "NA", "none"):
        gap = eight_people(); gap.loc[gap.id == "p3", "group"] = blank
        res = rt.analyse(gap, group_a="A", composition_col="share_contacts_A", n_perm=0, n_boot=0)
        e = res["estimators"]
        assert res["sample"]["recruits_with_a_delay"] == 5                      # p3 is out; p6 and p7 keep their delays
        assert (res["sample"]["group_a"], res["sample"]["group_b"]) == (4, 3) and abs(e["naive"] - 4 / 7) < 1e-12 and e["used"]["naive"] == 7
        # RDS-I: of group B's recruiters, p4 (B) and p8 (A) -> 1/2 in A; of group A's recruiters, p5 (B) -> all in B; p6 and p7 are out
        rp = e["recruitment_proportions"]
        assert (rp["recruits_of_a"], rp["recruits_of_b"]) == (1, 2) and abs(rp["b_to_a"] - 0.5) < 1e-12 and abs(rp["a_to_b"] - 1.0) < 1e-12
        # harmonic mean numbers of contacts: group A (2, 1, 2, 4) -> 4 / 2.25; group B (4, 2, 4) -> 3
        assert abs(e["rds1"] - 1.5 / (1.5 + 4 / 2.25)) < 1e-12
        note = [x for x in res["notes"] if "no group" in x]
        assert len(note) == 1 and note[0].startswith("1 participant has no group. This participant is left out of the two comparisons and of the four estimates.")
        assert "2 recruits who have a group, but whose recruiter has none, stay in the two comparisons" in note[0] and "recruitment proportions of RDS-I" in note[0]
    # p3 and p6 have no group: of the recruits of p3 only p7 has a group
    gap = eight_people(); gap.loc[gap.id.isin(["p3", "p6"]), "group"] = ""
    note = [x for x in rt.analyse(gap, group_a="A", n_perm=0, n_boot=0)["notes"] if "no group" in x][0]
    assert note.startswith("2 participants have no group. They are left out") and "1 recruit who has a group, but whose recruiter has none, stays in" in note
    # a participant with no group and no recruits: the note says nothing of recruits
    gap = eight_people(); gap.loc[gap.id == "p8", "group"] = ""
    note = [x for x in rt.analyse(gap, group_a="A", n_perm=0, n_boot=0)["notes"] if "no group" in x][0]
    assert note == "1 participant has no group. This participant is left out of the two comparisons and of the four estimates."
    # a group whose name is read as missing: the refusal says how many cells were read as missing, and which words are
    words = "empty or holds NA, N/A, NaN, NaT, None, NULL or <NA>, in capitals or not"
    for bad, kw, parts in ((eight_people().replace({"group": {"B": "None"}}), dict(group_a="A"), ("every participant with a group is in group 'A'; two groups are needed.", "3 cells of the column 'group' were read as missing", words)),
                           (eight_people().replace({"group": {"A": "NA"}}), dict(group_a="NA"), ("no participant has the group 'NA' (the values found are: B).", "5 cells of the column 'group' were read as missing", words)),
                           (eight_people().assign(group=""), dict(group_a="A"), ("no participant has the group 'A' (no value was found).", "8 cells of the column 'group' were read as missing", words)),
                           (eight_people().assign(group=["A", "", "A", "A", "A", "A", "A", "A"]), dict(group_a="A"), ("two groups are needed.", "1 cell of the column 'group' was read as missing", words))):
        try:
            rt.analyse(bad, n_perm=0, n_boot=0, **kw)
            raise AssertionError("accepted: " + parts[0])
        except ValueError as err:
            assert all(x in str(err) for x in parts), (parts, str(err))
    # with every cell filled the refusals say nothing of missing cells
    for bad, kw, text in ((eight_people().assign(group="A"), dict(group_a="A"), "every participant with a group is in group 'A'; two groups are needed."),
                          (eight_people(), dict(group_a="C"), "no participant has the group 'C' (the values found are: A, B).")):
        try:
            rt.analyse(bad, n_perm=0, n_boot=0, **kw)
            raise AssertionError("accepted: " + text)
        except ValueError as err:
            assert str(err) == text, str(err)


def test_clock_change():
    """Times that carry a time zone.  In Lisbon the clocks went forward on 30 March 2025: 01:00 became 02:00.  A seed finishes at
    00:30.  Five group A recruits start at 02:30, one hour later, and five group B recruits start at 00:45, a quarter of an hour
    later.  The delays must be 1 hour and 0.25 hours, so the difference is 0.75 hours.  Read by the clock alone, group A's delay
    would be 2 hours.  The same study written in UTC, with no time zone, must give the same figure."""
    rows = [("s", "", "B", "2025-03-29 23:00:00", "2025-03-30 00:30:00")]
    rows += [("a%d" % k, "s", "A", "2025-03-30 02:30:00", "2025-03-30 03:30:00") for k in range(5)]
    rows += [("b%d" % k, "s", "B", "2025-03-30 00:45:00", "2025-03-30 03:30:00") for k in range(5)]
    data = pd.DataFrame(rows, columns=["id", "recruiter_id", "group", "start_datetime", "finish_datetime"]).assign(degree=3)
    zoned = data.copy()
    for col in ("start_datetime", "finish_datetime"):
        zoned[col] = pd.to_datetime(zoned[col]).dt.tz_localize("Europe/Lisbon")
    res = rt.analyse(zoned, group_a="A", slot_hours=24, n_perm=0, n_boot=0)
    assert abs(res["stratified"]["mean_delay"]["difference_days"] - 0.75 / 24) < 1e-12, res["stratified"]["mean_delay"]
    assert any("carry a time zone" in x for x in res["notes"])
    in_utc = data.copy()
    for col in ("start_datetime", "finish_datetime"):
        in_utc[col] = zoned[col].dt.tz_convert("UTC").dt.tz_localize(None).dt.strftime("%Y-%m-%d %H:%M:%S")
    res = rt.analyse(in_utc, group_a="A", slot_hours=24, n_perm=0, n_boot=0)
    assert abs(res["stratified"]["mean_delay"]["difference_days"] - 0.75 / 24) < 1e-12 and not any("carry a time zone" in x for x in res["notes"])
    # one time column with a time zone and the other without is refused
    mixed = zoned.copy(); mixed["finish_datetime"] = pd.to_datetime(data["finish_datetime"])
    try:
        rt.analyse(mixed, group_a="A", slot_hours=24, n_perm=0, n_boot=0)
        raise AssertionError("accepted one time column with a time zone and one without")
    except ValueError as err:
        assert "carries a time zone" in str(err), str(err)


def test_toy_study():
    """the figures of the README; the p-values and intervals are held loosely, because they come from random numbers"""
    path = os.path.join(HERE, "toy_study.csv")
    res = rt.analyse(path, group_a="A", composition_col="share_contacts_A")
    s, st, wf, e = res["sample"], res["stratified"], res["within_family"], res["estimators"]
    assert (s["participants"], s["group_a"], s["group_b"], s["seeds"], s["recruits_with_a_delay"]) == (807, 202, 605, 6, 801)
    assert (st["slots_with_both_groups"], st["slots_in_all"]) == (71, 94)
    assert abs(st["mean_delay"]["difference_days"] - 0.5796477235) < 1e-9
    assert abs(st["late_share"]["difference"] - 0.0663) < 1e-4
    assert abs(st["rank"]["probability_index"] - 0.534) < 1e-3
    assert abs(st["mean_delay"]["p_value"] - 0.015) < 0.01
    assert abs(st["mean_delay"]["interval_95"][0] - 0.043) < 0.05 and abs(st["mean_delay"]["interval_95"][1] - 1.058) < 0.05
    assert wf["mixed_families"] == 49 and abs(wf["mean_delay"]["difference_days"] - 1.5072007275) < 1e-9
    assert abs(wf["mean_delay"]["p_value"] - 0.054) < 0.02
    assert abs(e["naive"] - 0.2503) < 1e-4 and abs(e["rds2"] - 0.2577) < 1e-4 and abs(e["rds1"] - 0.2891) < 1e-4 and abs(e["lu"] - 0.2928) < 1e-4
    text = rt.report(res)
    assert "THE STRATIFIED COMPARISON" in text and "Lu's estimator:" in text
    # whole days as time slots
    day = rt.analyse(path, group_a="A", slot_hours=24, n_perm=999, n_boot=200)
    assert abs(day["stratified"]["mean_delay"]["difference_days"] - 0.5214235850) < 1e-9


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("passed:", name)
    print("all tests passed")
