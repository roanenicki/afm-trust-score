# AFM Trust Score

**Is it surface, or is it noise?** A 0-100 quality score for atomic force microscopy scans.
ML for Microscopy Hackathon 3, challenge 1.12 (Data quality, Nanosurf).

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/roanenicki/afm-trust-score/blob/main/AFM_Trust_Score.ipynb)

Polished silicon is so flat that instrument noise can pass for roughness. An AFM crosses every line twice:
real detail appears in both passes, random noise does not. The score is built on that fact, so it needs no
training data and every point lost has a stated reason.

## Run it
**Colab:** open the badge above, store your Claude key as a secret named `ANTHROPIC_API_KEY` (key icon, notebook
access on), then choose *Runtime > Run all*. The notebook downloads the 40 scans itself. The key is optional;
with it, a full run makes a few hundred Claude calls.

**On a computer:**
```
pip install -r requirements.txt
pip install streamlit pytest
streamlit run app.py     # upload .nhf files
pytest                   # checks
```

**In Python:**
```python
from afm_trust import load_nhf, score
s = load_nhf("Albert_A_1.nhf")
r = score(s["forward"], s["backward"])
r["score"], r["flags"], r["signal_rms"], r["noise_rms"]
```

## What was checked in simulation, where the true surface is known
| Rank correlation with true fidelity, 300 new scans | As acquired | Line jumps removed first |
|---|---|---|
| **Trust score** | **0.78** | 0.85 |
| Line-to-line correlation | 0.69 | **0.87** |

Pure noise scores below 5. Running the notebook adds the results on the real scans.

## Files
| File | Role |
|---|---|
| `AFM_Trust_Score.ipynb` | the whole study, start here |
| `afm_trust.py` | reading, score, pictures |
| `simulate.py`, `experiments.py` | scans with a known truth, and the checks |
| `claude_judge.py` | Claude names the defect; it never changes the score |
| `agent.py` | Claude tunes a virtual microscope, against Bayesian optimisation and random search |
| `report.py` | fills the two-page write-up with the numbers of the run |
| `app.py` | Streamlit app |

## Limits
A blunt tip changes both passes alike, so it barely moves the score. Periodic samples are marked as ripple.
Compare scans with similar pixel sizes. Weights were set by hand on simulated scans.

## Credits
Data: Nanosurf (Héctor Corte-León, Hans Gunstheimer). File reading: [NSFopen](https://pypi.org/project/NSFopen/), MIT.
Code written during the hackathon with the help of Claude (Anthropic). MIT licence.
