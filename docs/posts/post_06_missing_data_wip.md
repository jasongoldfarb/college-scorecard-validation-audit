# Part 6: The missing data wasn't one thing

**Status:** Under construction. Do not publish until the Session 1 missingness
profile has been checked.

## Intended angle

Explain why a blank, structural not-applicable value, ordinary missing value,
and `PrivacySuppressed` marker should not automatically be treated as the same
thing. Show whether their patterns differ by institution sector or size, using
the verified profile rather than assuming a pattern.

## Evidence and checks before drafting

- Complete the Session 1 missingness profile and verify its population and
  variable definitions.
- Separate `PrivacySuppressed` from structural not-applicable and standard
  missing values in the source data.
- Check the profile by sector and size and confirm the denominators.
- Avoid describing missingness as random or non-random without evidence.
- Distinguish a missingness description from a model-readiness score.

## Planned visual

Missingness and suppression heatmap by sector.

## Series handoff

Part 6 of a 7-part public audit series. Next: compare the AutoML result with
the audit slices, if the evidence supports a result post.

## Draft notes

- Do not reuse counts from the preliminary local pipeline unless the population
  and fields have been reconciled with the settled modeling scope.
- Add one plain, human sentence and avoid em dashes.
