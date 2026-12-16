"""WSInsight is a toolkit for fast patch-based inference on whole slide images."""

from __future__ import annotations

import os

# Force ASCII progress bars for tmux compatibility.
# Must be set before tqdm is first imported anywhere in the package.
os.environ.setdefault("TQDM_ASCII", " =")


def _harden_tqdm_against_resize() -> None:
    """Make every tqdm bar survive terminal / tmux resizes.

    Three changes are applied process-wide:

    1. ``dynamic_ncols=True`` becomes the default for every bar, so tqdm
       re-queries the terminal width on each refresh instead of caching the
       width it saw at construction time (which is what leaves garbage on
       screen after a resize).
    2. A ``SIGWINCH`` handler clears and immediately redraws every live bar
       the moment the terminal is resized, instead of waiting for the next
       ``update()`` call. This is the "reflash the whole bar on resize"
       behaviour.
    3. Every reported terminal width loses one column, because tqdm pads a bar
       to exactly ``ncols`` and a full-width bar leaves the closing ``]`` in
       the final cell, which the terminal renders as an overflow.

    All are best-effort: any failure (e.g. tqdm not installed, handler
    installed from a non-main thread) is swallowed so importing wsinsight
    never fails because of progress-bar cosmetics.
    """
    try:
        from tqdm import std as _tqdm_std
    except Exception:
        return

    # 1. Default every bar to dynamic_ncols so width is recomputed each refresh,
    #    and to ascii=" =" so third-party bars match the rest of the ecosystem.
    # Sentinels are deliberately NOT package-prefixed: these packages share one
    # env and land in one process, so a per-package sentinel would let each of
    # them wrap __init__ and chain another SIGWINCH handler.
    if not getattr(_tqdm_std.tqdm, "_tqdm_resize_hardened", False):
        _orig_init = _tqdm_std.tqdm.__init__

        def _init(self, *args, **kwargs):  # noqa: ANN001
            kwargs.setdefault("dynamic_ncols", True)
            kwargs.setdefault("ascii", " =")
            _orig_init(self, *args, **kwargs)

        _tqdm_std.tqdm.__init__ = _init
        _tqdm_std.tqdm._tqdm_resize_hardened = True

    if not getattr(_tqdm_std, "_tqdm_width_margin_applied", False):
        _orig_shape = _tqdm_std._screen_shape_wrapper

        def _screen_shape_with_margin():
            probe = _orig_shape()
            if probe is None:
                return probe

            def _probe_one_short(fp):  # noqa: ANN001
                cols, rows = probe(fp)
                return (cols - 1 if cols else cols), rows

            return _probe_one_short

        _tqdm_std._screen_shape_wrapper = _screen_shape_with_margin
        _tqdm_std._tqdm_width_margin_applied = True

    # 2. Redraw all active bars on terminal resize (SIGWINCH).
    try:
        import os
        import signal

        if not hasattr(signal, "SIGWINCH"):
            return  # not POSIX (e.g. Windows); nothing to do
        if getattr(_tqdm_std.tqdm, "_tqdm_winch_installed", False):
            return

        _prev_handler = signal.getsignal(signal.SIGWINCH)

        def _on_winch(signum, frame):  # noqa: ANN001
            # tqdm falls back to COLUMNS/LINES when the ioctl fails (redirected
            # fp); a stale pair exported by the shell would pin the old width.
            os.environ.pop("COLUMNS", None)
            os.environ.pop("LINES", None)
            for inst in list(getattr(_tqdm_std.tqdm, "_instances", [])):
                # One bar that cannot be redrawn must not cost the others their
                # repaint, so each is isolated rather than the loop as a whole.
                try:
                    if inst.disable:
                        continue
                    pos = abs(inst.pos)
                    inst.moveto(pos)
                    # tqdm's own clear() blanks the line by writing as many
                    # spaces as the *old* width; once the terminal has shrunk
                    # that padding wraps and walks the bar down a row per
                    # resize. Erase to end of line, then drop the status
                    # printer so it stops padding to the pre-resize length.
                    inst.fp.write("\r\x1b[K")
                    inst.moveto(-pos)
                    inst.sp = inst.status_printer(inst.fp)
                    inst.refresh(nolock=True)
                except Exception:
                    continue
            # Chain to whatever handler was installed before us.
            if callable(_prev_handler):
                _prev_handler(signum, frame)

        signal.signal(signal.SIGWINCH, _on_winch)
        _tqdm_std.tqdm._tqdm_winch_installed = True
    except (ValueError, OSError):
        # signal.signal raises ValueError off the main thread; ignore.
        pass


_harden_tqdm_against_resize()

# Silence TensorFlow info / oneDNN notices. TF is pulled in transitively by
# some deps (e.g. stardist, histomicstk); these vars must be set BEFORE the
# very first ``import tensorflow`` happens anywhere in the process. Putting
# them here ensures both the ``wsinsight`` console script and ``python -m
# wsinsight`` honor them, since ``wsinsight/__init__.py`` is imported first
# in either case.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")  # 3 = ERROR only
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
# StarDist runs TF in the same process as PyTorch inference; without memory
# growth TF reserves nearly all GPU memory and the classifier then OOMs.
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")

try:
    from ._version import __version__
except ImportError:
    __version__ = "0.0.unknown"
