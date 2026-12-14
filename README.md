# Impact test rig: live force logger

Data acquisition for a drop-weight impact test rig that drops steel ball bearings onto thin samples such as composite laminates and screen protectors.

A PCB Piezotronics **208C03** ICP force sensor sits under the test bed. A **485B39** USB signal conditioner powers the sensor and sends its signal to a laptop, where it shows up as a sound card. This script reads it at 48 kHz and:

- shows the force trace live, with peak, minimum and current force
- **detects each impact automatically** and reports its peak force, contact duration and impulse
- saves every sample to CSV, plus a second CSV with one row per impact

## Running it

```
pip install -r requirements.txt
python impact_logger.py              # with the 485B39 plugged in
python impact_logger.py --simulate   # no hardware: synthetic ball drops
python impact_logger.py --help       # all settings
```

Set `--sensitivity` to the mV/lbf figure on your sensor's calibration certificate (the 208C03 nominal is 10 mV/lbf, which gives 444.8 N/V).

## Output

`<name>_208C03_485B39_<timestamp>.csv` holds one row per sample: `time_s, raw_daq_units, voltage_zeroed_V, force_N, force_display_N`. The settings used are written at the top as `#` comment lines, so read it with `pandas.read_csv(path, comment="#")`.

`..._impacts.csv` holds one row per impact: `impact, peak_time_s, peak_force_N, duration_ms, impulse_Ns`. Rebounds of the ball are logged as separate, smaller impacts.

## How impacts are measured

Peaks are taken from the **unfiltered** signal. A ball impact lasts well under a millisecond, so any heavy low-pass filter flattens it: a first-order 50 Hz filter reads a 400 N, 0.3 ms impact as about 23 N. The optional low-pass filter (`--display-cutoff`, 2 kHz by default) only smooths the trace on screen.

An impact starts when force passes `--threshold` (20 N by default) and ends when it drops below half of that. Impulse is the area under the force curve during the impact.

## Testing

`--simulate` generates a ball drop every 1.5 s: a half-sine impact of known size followed by two smaller bounces, plus sensor noise and a DC offset. Over a 7-second run the logger found every impact, with peak forces within 0.5% of the true values. Detection gives identical results whatever the audio block size, so impacts that fall across two blocks are handled correctly.
