# Example outputs

- `demo_report.html` - self-contained analysis report for a synthetic
  feed-forward peak compressor (threshold -24 dB, ratio 4:1, 6 dB knee,
  5 ms attack, 120 ms release).
- `demo_analysis.json` - the complete measurement and model for that report.
- `demo_model.json` - the model on its own.
- `hise_demo/` - the generated HISE export for the demo model (measured curve
  baked in, with live threshold/ratio/attack/release and other controls).
- `hise_parametric/` - the same model exported with `--parametric`, so the
  gain computer is a pure threshold/ratio/knee formula.
- `hise_la2a/` - the demo model exported with `--profile la2a`: only Input
  Drive, Peak Reduction and Output Gain are exposed.
- `hise_fairchild/` - the demo model exported with `--profile fairchild`:
  input, threshold, ratio, attack, release/time constant, output and stereo
  mode.
- `hise_la2a_dual/` - an LA-2A-style feedback model with a dual-stage release,
  exported with the `la2a` control profile.
- `dual_model.json` - the model used for the dual-release example.

Open `demo_report.html` in a browser. The report is self-contained and does not
need a web server.

To reproduce the demo from scratch, run the synthetic self test:

```powershell
python -m complens selftest --quick --out selftest
```

The self test writes its own reports and HISE exports under `selftest/`.
