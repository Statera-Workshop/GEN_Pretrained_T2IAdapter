# GEN_Pretrained_T2IAdapter

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 1).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | public pretrained weights, inference only |
| Data | prompts / KITTI-MOTS frames |
| Verdict | **pass** - follows the edge map |
| Metric | edge F1 = **0.6307** (reference: chance / trivial baseline = 0.3798) |
| Compute | 0.004 GPU-h on one RTX 4090, seed 777 |

![samples](results/samples.png)

## Notes

chance = F1 against another frame's edges

## Method and Workshop deviations

See the docstring at the top of `code/diffgen.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/diffgen.py --model t2iadapter
python - <<'EOF'
import json; print(json.load(open("runs/dgen_t2iadapter/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
