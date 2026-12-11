# Contributing

Use an isolated branch and describe the concrete behavior your change improves. Include the configuration, dataset provenance, checkpoint SHA-256, and evaluation protocol for any numerical result.

Before submitting:

```bash
python -m compileall -q dg_pft basicsr scripts inference.py train.py evaluate.py
python -m unittest discover -s tests -v
```

Do not commit generated training data, checkpoints, private paths, or experiment logs. Keep third-party attribution and licenses intact. GPU-dependent changes should include the device, PyTorch/CUDA versions, command, and observed outcome. Report exploratory or incomplete results explicitly.

An optional GitHub Actions workflow is provided as `.github/source-checks.example.yml`.
To enable it, copy it to `.github/workflows/checks.yml` using an account/token with workflow-write permission. The template is not active in this release; the checks above run locally without GitHub Actions.
