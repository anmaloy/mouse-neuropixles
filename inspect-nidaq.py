"""
inspect_nidaq_channels.py
=========================

Standalone helper to identify which NIDAQ channel now carries which signal
after the photodiode / sync-wave / stim-TTL streams were split onto separate
channels.

It reads the `nidq` stream, then for every channel:
  - analog channels (XA*)      -> plotted raw
  - the digital word (XD*)      -> decomposed into its 16 bits; every bit that
                                   actually toggles gets its own trace
and prints edge-interval + duty-cycle stats per signal to help you tell them
apart:
  - photodiode : analog, continuously varying, ~500 ms trial structure
  - sync wave  : clean periodic square wave
  - stim TTL   : ~500 ms on / 500 ms off square wave

Run it directly, or import `inspect_nidaq_channels` / `summarize_channel`.

    python inspect_nidaq_channels.py                 # whole recording, full res
    python inspect_nidaq_channels.py --start 120 --dur 20   # optional zoom window

Nothing here is written back to disk except (optionally) a PNG of the figure.
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import spikeinterface.extractors as se
import matplotlib
matplotlib.use('TkAgg')

# --- Point this at your session. By default it reuses configure_experiment() ---
# from process_units so paths stay consistent; edit BASE_PATH to override.
try:
    from process_units import configure_experiment
    BASE_PATH = configure_experiment()["base_path"]
except Exception:
    BASE_PATH = "SGL_DATA/mouse05/mouse05_g0"  # <-- edit if import fails


def _rising_edges(binary):
    """Indices of 0->1 transitions in a 0/1 array."""
    return np.where(np.diff(binary.astype(np.int8)) == 1)[0] + 1


def summarize_channel(name, sig, fs, is_binary):
    """Print interval / duty-cycle stats to help identify the signal."""
    if is_binary:
        b = (sig > 0.5).astype(np.int8)
        rises = _rising_edges(b)
        duty = float(b.mean())
        if rises.size >= 2:
            iv = np.diff(rises) / fs
            print(f"  {name:16s} DIGITAL  rising edges={rises.size:5d}  "
                  f"period~{np.median(iv):.3f}s (min {iv.min():.3f}, max {iv.max():.3f})  "
                  f"duty={duty:.2f}")
        else:
            print(f"  {name:16s} DIGITAL  rising edges={rises.size:5d}  "
                  f"(too few to time)  duty={duty:.2f}")
    else:
        # Rough "how square is it" hint: fraction of samples near the extremes.
        lo, hi = np.percentile(sig, [5, 95])
        span = hi - lo if hi > lo else 1.0
        near_ext = np.mean((sig < lo + 0.1 * span) | (sig > hi - 0.1 * span))
        print(f"  {name:16s} ANALOG   range=[{sig.min():.1f}, {sig.max():.1f}]  "
              f"std={sig.std():.1f}  near-extremes={near_ext:.2f} "
              f"({'square-ish' if near_ext > 0.7 else 'continuous'})")


def _collect_signals(rec):
    """Return list of (label, signal, is_binary) for every plottable channel."""
    fs = rec.get_sampling_frequency()
    signals = []
    for cid in rec.get_channel_ids():
        trace = rec.get_traces(channel_ids=[cid]).flatten()
        if "XD" in str(cid):  # digital word -> split into active bits
            word = trace.astype(np.uint16)
            for bit in range(16):
                b = ((word & (1 << bit)) > 0).astype(np.uint8)
                if b.min() != b.max():  # bit actually toggles
                    signals.append((f"{cid} bit{bit}", b, True))
        else:
            signals.append((str(cid), trace, False))
    return signals, fs


def inspect_nidaq_channels(base_path=BASE_PATH, start=None, dur=None, save_path=None):
    """Load the nidq stream, print per-channel stats, and plot each signal."""
    print(f"Reading nidq stream from: {base_path}")
    rec = se.read_spikeglx(base_path, stream_name="nidq")
    fs = rec.get_sampling_frequency()
    n = rec.get_num_samples()
    total_s = n / fs
    print(f"  fs={fs:.1f} Hz, duration={total_s:.1f}s, channels={list(rec.get_channel_ids())}")

    signals, fs = _collect_signals(rec)
    if not signals:
        print("No plottable channels found.")
        return

    # Plot the whole recording at full resolution by default so you can zoom /
    # pan freely and see real detail. --start/--dur only restrict the view if
    # you explicitly pass them.
    i0 = 0 if start is None else max(0, int(start * fs))
    i1 = n if dur is None else min(n, i0 + int(dur * fs))
    t = np.arange(i0, i1) / fs

    print(f"\nPer-channel summary (full recording):")
    for name, sig, is_bin in signals:
        summarize_channel(name, sig, fs, is_bin)

    print(f"\nPlotting {(i1 - i0) / fs:.1f}s at full resolution "
          f"({i1 - i0:,} samples/channel) — this may take a moment.")

    # One subplot per signal, sharing the x-axis. No decimation: full-resolution
    # so zooming in reveals the true samples rather than a decimated stand-in.
    k = len(signals)
    fig, axes = plt.subplots(k, 1, figsize=(14, 1.6 * k + 1), sharex=True)
    if k == 1:
        axes = [axes]
    for ax, (name, sig, is_bin) in zip(axes, signals):
        ax.plot(t, sig[i0:i1], lw=0.6, color="black")
        ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=8)
        ax.margins(x=0)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(f"NIDAQ channels  ({t[0]:.1f}-{t[-1]:.1f}s)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.98])

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"\nSaved figure to {save_path}")

    plt.show()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Plot each NIDAQ channel to identify signals.")
    p.add_argument("--base-path", default=BASE_PATH)
    p.add_argument("--start", type=float, default=None, help="optional window start (s); default = 0")
    p.add_argument("--dur", type=float, default=None, help="optional window duration (s); default = whole recording")
    p.add_argument("--save", default=None, help="optional PNG output path")
    args = p.parse_args()
    inspect_nidaq_channels(args.base_path, start=args.start, dur=args.dur, save_path=args.save)
