# Beamforming demo

## Start

Use Python 3.11 with PyTorch installed. From the workspace root (`D:\vid-to-audio`), install the web dependencies if needed and run the app:

```powershell
python -m pip install flask flask-cors
python beamforming_fyp/demo/app.py
```

Open [http://localhost:5000](http://localhost:5000) for the guided demo. The advanced dashboard is at [http://localhost:5000/advanced](http://localhost:5000/advanced).

At startup, the server loads the newest cache file in each scenario cache folder and looks for the model checkpoints in:

- `beamforming_fyp/checkpoints_rowsplit_v1/` (O1_28)
- `beamforming_fyp/checkpoints_city9/` (City_9)

The startup log reports which cache and model files were loaded. A scenario without a cache is unavailable; a missing model is reported and shown as a reactive fallback with zero model confidence.

## Reading the demo

- **Dataset sample:** ten observed positions are passed to each model, which predicts five future beam labels. The reference labels are the channel-optimal labels stored in the test cache.
- **Reactive baseline:** holds the geometric beam at the last observed position for all five future steps. This is a simple no-motion-prediction reference.
- **Draw a path:** the server resamples the recent drawn segment into ten inputs at approximately the training step spacing and predicts five steps ahead. Amber beams are geometry-only references. A drawn path has no channel-derived ground truth, so the demo does not report an accuracy score for it.
- **Results tabs:** charts and tables are precomputed from the CSV files in `results_final/`; they are aggregate experiment results, not measurements from the current screen sample.

## Sections

| Section | What it shows |
|---|---|
| Scenario bar | O1_28 at 28 GHz (LOS) or City_9 at 3.5 GHz (urban NLOS) |
| Dataset samples | Curated examples from the scenario's held-out test split |
| Beam map | Base station, observed/future path, and beam directions |
| Model tabs | Transformer, LSTM, GRU, Reactive, or a side-by-side comparison |
| Playback | Move through the five future prediction steps |
| Results | Aggregate model comparison from saved experiment CSVs |
| Confidence / Top-K / Horizon | Saved threshold, beam-search, and per-step evaluation summaries |
