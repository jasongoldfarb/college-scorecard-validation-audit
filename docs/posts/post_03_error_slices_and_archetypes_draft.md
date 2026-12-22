# Post 3: The Transfer Portal Blind Spot, Error Slices, and Anonymized Archetypes

Right now, everyone in college sports is obsessed with the transfer portal.

Higher ed has its own transfer portal—except in standard federal graduation metrics (`C150_4`), a student who transfers to another school does not count as a win. They count as a miss.

In Part 2, all three models flagged 10 out of 10 public associate-predominant colleges that actually cleared the 50% graduation floor. Then I added transfer-out rates (`TRANS_4`) to the frozen 1,856-institution cohort—and the entire picture flipped.

**1. The "Transfer Portal" Blind Spot (Slide 1)**
Once you count students who transfer out, the error buckets look completely different across both sectors:

* **Public associate-predominant colleges (`n = 106`):** The share reaching at least 50% jumps from **9.4% to 58.5%**, and the sector median rises from **35.0% to 53.9%**:
  * **10 schools (9.4%)** cleared 50% on `C150_4` alone (median 53.4%, jumping to 72.8% combined). All 3 models still flagged 100% of them.
  * **52 schools (49.1%)** flipped from "below the bar" to `>= 50%` once `TRANS_4` was added (median `C150_4` of 39.7% + median `TRANS_4` of 19.8% = **58.9% combined**). Yet 98.1% to 100% were still flagged.
  * **44 schools (41.5%)** remained below 50% even after adding transfer-out.
  Under a graduation-plus-transfer definition of student success, blanket-flagging the sector misclassifies nearly **60% of the sector**.
* **High-transfer core four-year misses (`n = 67`):** Over half (**56.3%**) of Domain-Aware AutoGluon's core four-year false negatives are high-transfer schools (`TRANS_4 >= 20%`). Their median `C150_4` is 43.7%, their median `TRANS_4` is 32.7%, and **100% of them** clear 50% combined (median **77.3%**).

*(One data caveat: `TRANS_4` is exact 0.0 for 32.3% of core four-year and 40.7% of private associate-predominant schools vs. just 2.8% of public associate-predominant schools, reflecting IPEDS reporting rules rather than true zero transfers.)*

**2. Who Else Absorbs the False Positives? (Slide 2)**
Transfers are not the only thing a narrow yardstick punishes. Even outside the public associate-predominant sector, false positives are not randomly distributed. Using Domain-Aware AutoGluon at `p >= 0.50`:

* **AY2018-19 Pell share (`PCTPELL`):** From Q1 (`<= 25.7%`) to Q4 (`>= 47.7%`), the false positive rate jumps more than **15x**—from **4.6%** (`18/392`) to **72.0%** (`90/125`).
* **Admissions policy (`OPENADMP`):** Open-admissions institutions (`n = 312`) face an **80.3%** false positive rate (`57/71`), compared to **15.6%** (`157/1,009`) for selective and other institutions (`n = 1,544`).
* **Core four-year false positives (`n = 175`):** The core four-year schools clearing the 50% bar (median `C150_4` of 55.4%) that still get flagged tend to be smaller (1,025 median undergrads) with higher Pell shares (43.5% median).

**The takeaway from this 3-part audit:**
AutoML did not fail because the algorithms were weak. It failed because we asked a model to predict a narrow yardstick (`C150_4 < 0.50`) across institutions with fundamentally different missions.

When the target definition penalizes open-access and transfer-heavy schools, swapping models or tuning features just reproduces the same structural false positives. The highest-leverage work in applied ML still happens before `model.fit()`.

## First Comment (Repo Link)
Catch up on the full 3-part audit:
• Part 1 (EDA & data traps): `[Link to Part 1]`
• Part 2 (AutoML benchmark & paired bootstrap): `[Link to Part 2]`

Full Part 3 aggregate tables (`post3_transfer_context.csv`, `post3_error_slices.csv`, `post3_model_disagreement.csv`, `post3_archetypes.csv`) and reproducible analysis code are in the repo here: https://github.com/jasongoldfarb/college-scorecard-validation-audit

*(All numbers come from the frozen 1,856-institution historical modeling cohort; all reporting is strictly aggregated with no individual institutions named, and small cells with n < 5 are suppressed.)*
