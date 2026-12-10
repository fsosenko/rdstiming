# rdstiming

The timing test for respondent-driven sampling (RDS), and four estimators of a group's share. It goes with the paper

> [Authors]. "The race to the stop: a timing assumption that respondent-driven sampling needs, what its failure costs, and how to test and guard against it." [Under review.]

## What it does

For one study and one variable with two groups, group A and group B, `rdstiming.py` gives:

1. **the stratified comparison**, which is the test of the timing assumption;
2. **the within-family comparison**;
3. **four estimates of group A's share of the population**: the naive share, RDS-II, RDS-I and Lu's estimator. Lu's estimator is given only if the data hold the ego-network composition.

## Files

| File | Content |
|---|---|
| `rdstiming.py` | the function; it also runs from the command line |
| `toy_study.csv` | a simulated study of 807 participants, with ego-network data; not real data. Group A is 30.0% of its population. |
| `example_output.txt` | the output for the toy study |
| `test_rdstiming.py` | tests; run them with `python3 test_rdstiming.py` |
| `pyproject.toml` | for `pip install .`; not needed to use the function |

## Requirements

Python 3.9 or later, with `numpy` 1.22 or later and `pandas` 1.5 or later.

## Use

Command line (on Windows, type `python` in place of `python3`):

```
python3 rdstiming.py toy_study.csv --group-a A --composition share_contacts_A
```

Python:

```python
import rdstiming

result = rdstiming.analyse("toy_study.csv", group_a="A", composition_col="share_contacts_A")
print(rdstiming.report(result))
```

`result` is a dictionary that holds every figure.

## Data

A CSV file, or a pandas DataFrame, with one row per participant.

| Column | Content | Format |
|---|---|---|
| `id` | the participant's identifier | unique |
| `recruiter_id` | the identifier of the participant's recruiter | empty for a seed |
| `group` | the participant's group | `--group-a` gives the value that marks group A; every other value is group B |
| `start_datetime` | the date and time at which the participant started the survey | `YYYY-MM-DD HH:MM:SS`, for example `2025-03-03 14:05:10` |
| `finish_datetime` | the date and time at which the participant finished the survey | `YYYY-MM-DD HH:MM:SS` |
| `degree` | the participant's number of contacts | a number greater than zero, for every participant |
| any name; optional | the ego-network composition: the share of the participant's contacts who are in group A | a number from 0 to 1; name the column with `--composition` |

All dates and times must be in one time zone. If the clocks changed during the study (summer time), a delay that spans the change is one hour out, unless the times are written in UTC or carry their time zone, as a DataFrame can hold them. With a time zone, the delays are counted in true time, and the time slots follow the clock as it is written.

A cell is read as missing if it is empty or holds `NA`, `N/A`, `NaN`, `NaT`, `None`, `NULL` or `<NA>`, in capitals or not; a group must not have one of these names. Every participant needs a number of contacts: if a participant has none, or zero or less, the data are refused, and the message names the participants. For other gaps (no group, no time), the notes in the output say how many participants were left out, and of what.

## Options

| Command line | Python | Meaning | Default |
|---|---|---|---|
| `--group-a` | `group_a` | the value of the group column that marks group A | none; it must be given |
| `--id`, `--recruiter`, `--group`, `--start`, `--finish`, `--degree` | `id_col`, `recruiter_col`, `group_col`, `start_col`, `finish_col`, `degree_col` | the names of the columns, if they are not those of the table above | the names in the table |
| `--composition` | `composition_col` | the column with the ego-network composition | none |
| `--composition-refers-to own` | `composition_refers_to="own"` | the composition column holds the share of contacts who are in the participant's own group | the share who are in group A |
| `--slot-hours` | `slot_hours` | the width of a time slot, in hours | 6 |
| `--late-after-days` | `late_after_days` | a delay is late if it is longer than this | 1 |
| `--n-perm` | `n_perm` | the number of permutations | 4999 |
| `--n-boot` | `n_boot` | the number of bootstrap samples | 2000 |
| `--seed` | `seed` | the seed of the random numbers | 1 |
| `--dayfirst` | `dayfirst=True` | dates are written with the day first, as in `31/03/2025 14:05` | month first |
| `--time-unit` | `time_unit` | the two time columns hold numbers, not dates: `days`, `hours`, `minutes` or `seconds`, counted from the midnight before the study began | `days` |
| `--sep` | `sep` | the character between the columns of the CSV file | `,` |
| `--json FILE` | | also write the full result to a file | |
| `--slots-csv FILE` | | also write the table of delays by time slot to a file | |

## What is computed

**Delay.** For each recruit: the time from the recruiter's `finish_datetime` to the recruit's own `start_datetime`, in days.

**Stratified comparison.** Recruits are sorted into time slots by the recruiter's `finish_datetime`. Within the slots that hold recruits of both groups, group A is compared with group B on three statistics:

- mean delay: the difference, combined across slots with weights n_A n_B / (n_A + n_B);
- late share: the same for the share of delays longer than one day;
- ranks: the share of pairs, one recruit from each group in the same slot, in which the group A recruit took longer; a tie counts as half a pair. The p-value printed with it is that of the paper's rank statistic, which weights the slots, and not a test of this share.

P-values are two-sided, from permuting the group labels within slots. The 95% intervals are from a recruiter-cluster bootstrap, by the percentile method. The comparison is not computed if a group has fewer than five recruits with a delay.

**Within-family comparison.** Over the recruiters with recruits from both groups: the mean of the difference between the mean delay of the group A recruits and that of the group B recruits. The p-value is two-sided, from permuting the group labels within families.

**Estimators.** D_A and D_B are the harmonic means of the numbers of contacts of the sampled members of group A and of group B.

- Naive share: group A's share of the sample.
- RDS-II (Volz and Heckathorn 2008): the sum of 1/degree over the sampled members of group A, divided by the sum over all participants.
- RDS-I (Salganik and Heckathorn 2004): S_BA D_B / (S_BA D_B + S_AB D_A). S_XY is the proportion of the recruits of group X's recruiters who are in group Y.
- Lu's estimator (Lu 2013, equation 10): s_BA D_B / (s_BA D_B + s_AB D_A). s_XY is the mean, over the sampled members of group X, of the share of their contacts who are in group Y.

## References

Lu, X. 2013. "Linked Ego Networks: Improving Estimate Reliability and Validity with Respondent-Driven Sampling." *Social Networks* 35(4):669–85.

Salganik, M. J., and D. D. Heckathorn. 2004. "Sampling and Estimation in Hidden Populations Using Respondent-Driven Sampling." *Sociological Methodology* 34(1):193–239.

Volz, E., and D. D. Heckathorn. 2008. "Probability Based Estimation Theory for Respondent Driven Sampling." *Journal of Official Statistics* 24(1):79–97.

## Authors and licence

[Authors' names and contact: to be added.]

[Licence: to be chosen by the authors.]
