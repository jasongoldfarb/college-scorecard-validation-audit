# Part 7: AutoML found a better model. Better for whom?

**Status:** Under construction. Do not publish until model and audit results
are complete and reviewed.

## Intended angle

Compare headline performance with group-level false-negative rates. Choose the
story only after seeing the results:

- **Angle A:** headline performance improves while some slice gaps persist or
  widen.
- **Angle B:** headline and slice results improve, with an explanation of what
  depended on proxies, missingness, or the threshold.

Do not assume either outcome in advance.

## Evidence and checks before drafting

- Complete Sessions 3 and 4 and review the run log, OOF predictions, and
  untouched holdout results.
- Report model, library version, time budget, seed, search space, and metric.
- Compare both the default 0.50 threshold and matched top-25% flag capacity.
- Include false-negative counts over actual positives and 95% Wilson
  confidence intervals; flag slices with fewer than 15 positives.
- Check the sensitivity cutoffs and avoid generalizing beyond the institution
  population and this AutoML setup.

## Planned visual

Headline-versus-slice miss-rate dumbbell chart with confidence intervals.

## Draft notes

- Use “flags these institutions less reliably,” not “is biased.”
- Explain that institution-level findings do not describe individual students.
- Add one plain, human sentence and avoid em dashes.
