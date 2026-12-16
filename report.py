"""Fill the two-page write-up with the numbers this run produced."""


def write(path, table, rho, ladder_rho, tunes, real, blind=None, agree=None, cost=0.0, model=""):
    best, worst = table.iloc[0], table.iloc[-1]
    inflated = ((table.raw_rms / table.signal_rms.clip(lower=1e-12)) > 1.1).sum()
    drop = real.pivot_table(index=["name", "defect"], columns="level", values="score")
    falls = (drop[4] < drop[0]).mean()
    rival = rho.drop(index="trust score")
    t, r = rho.loc["trust score"], rival.max()
    if blind is None:
        claude = "The Claude step was not run."
    else:
        hit = (blind.truth == blind.claude).mean()
        claude = (f"Claude ({model}) sees only the pictures and one measured number, never the score. On {len(blind)} simulated scans "
                  f"with one known defect each, it named the right one {hit:.0%} of the time (guessing gives 17%). "
                  f"On the real scans, its 'usable for roughness' verdict matched 'score of at least 50' in {agree:.0%} of cases. "
                  f"API cost of this run: ${cost:.2f}.")
    text = f"""# AFM Trust Score: is it surface, or is it noise?

Challenge 1.12, Data quality (Nanosurf)

## Problem
Polished silicon is so flat that instrument noise can look like roughness. One image cannot settle the question.

## Method
An AFM crosses every line twice. Real detail appears in the trace and the retrace; random noise does not.
After removing the lag between passes, we compute six parts and multiply them into a score from 0 to 100:

| Part | Weight | Physical meaning |
|---|---|---|
| Trace/retrace agreement | 30% | share of the height variation that repeats |
| Continuity | 20% | neighbouring lines look alike |
| Resolution | 20% | finest detail where signal still exceeds noise (Fourier ring correlation = 0.5) |
| Line jumps | 15% | height steps between lines |
| Periodic ripple | 10% | mains hum or vibration |
| Scars | 5% | streaks along single lines |

The product means one serious defect cannot be hidden by good marks elsewhere. The same calculation separates
measured roughness into a surface part and a noise part. Nothing is trained on the real scans. {claude.split('.')[0] + '.' if blind is None else 'Claude adds a diagnosis in words but never changes the score.'}

## Results on the Nanosurf scans ({len(table)} images)
- Highest: **{best['name']}**, {best.score:.0f}/100. Lowest: **{worst['name']}**, {worst.score:.0f}/100. Median: {table.score.median():.0f}.
- In {inflated} of {len(table)} images, noise and other non-repeating signal inflate the roughness by more than 10%.
- After adding severe noise, line jumps or scars to real scans, the score fell in {falls:.0%} of the trials.

## Checks with a known answer (simulation)
- On 300 simulated scans not used for design, rank correlation with true fidelity is **{t.fidelity:.2f}**;
  the best simple rival reaches {r.fidelity:.2f} ({rival.fidelity.idxmax()}).
- If line jumps are first removed from the comparison, the figures are {t.fidelity_lines_fixed:.2f} and {r.fidelity_lines_fixed:.2f}
  ({rival.fidelity_lines_fixed.idxmax()}).
- Making one defect worse step by step lowers the score (mean rank correlation, worst defect: {ladder_rho.min():.2f}, {ladder_rho.idxmin()}).
- **As a reward:** tuning speed and gain of a toy microscope with 15 scans gave a mean fidelity of {tunes.fidelity_chosen.mean():.2f}.
  The best possible is {tunes.fidelity_best_possible.mean():.2f}; an average setting gives {tunes.fidelity_random_setting.mean():.2f}.

## Claude as a second reader
{claude}

## Limits
- **Tip wear is only partly seen.** A blunt tip changes both passes in the same way, so the score moves little.
  Follow the resolution over a series with a known order; we had no confirmed tip-wear labels.
- A truly periodic sample (a grating) is marked as ripple, and real steps can be flagged as directional.
- The score depends on pixel size. Compare scans taken with similar settings.
- The weights were set by hand on simulated scans. No expert labels were available for the real ones.

## Disclosure
Code and text were prepared during the hackathon with the help of Claude (Anthropic) and reviewed by the author.
Data: Nanosurf, challenge 1.12. File reading: NSFopen (Nanosurf, MIT licence).
"""
    open(path, "w", encoding="utf-8").write(text)
    return text
