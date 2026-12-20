"""Agent 1's perception as a separate worker process: detect, track and pose one clip; write the tracks (pickle).

The API server starts this instead of running PyTorch in its own threads: deep-learning runtimes (PyTorch, ONNX
Runtime, XGBoost) each bring an OpenMP runtime, which can deadlock inside a long-running server on macOS; a process
per job isolates them, and a crash cannot take the server down. The edge box runs the same way.

  python -m workload.run_clip VIDEO OUT.pkl [--snapshot cam.jpg]
Progress (0..1) is written to OUT.pkl.progress while it runs. The engine then classifies the tracks
(agent.analyse_tracks) in its own process, which never loads PyTorch.
"""
import argparse
import sys
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('video')
    ap.add_argument('out')
    ap.add_argument('--fps', type=float, default=10.0)
    ap.add_argument('--snapshot', default='')
    a = ap.parse_args(argv)
    import pickle
    from . import agent
    prog = Path(a.out + '.progress')
    tracks, info = agent.perceive_video(a.video, a.fps, progress=lambda p: prog.write_text(f'{p:.3f}'),
                                        snapshot=a.snapshot or None)
    Path(a.out).write_bytes(pickle.dumps({'tracks': tracks, 'info': info}))
    prog.unlink(missing_ok=True)


if __name__ == '__main__':
    sys.exit(main())
