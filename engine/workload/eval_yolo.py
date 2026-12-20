"""Stage 2-3 for the detector: Ultralytics validation of the person class on real construction-site photos.

Data: CHVG (Ferdous & Ahsan 2022, figshare 10.6084/m9.figshare.19625166, CC BY 4.0): 1,699 site images, 4,674 person
boxes (Pascal VOC). Only 'person' is used (COCO class 0, what Agent 1 tracks). The models never saw these images.
Run: .venv/bin/python -m workload.eval_yolo [yolo11m.pt yolo11s.pt ...]  -> MLflow experiment 'agent1-detector'
"""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from .mlops import ROOT, log_run

DATA = ROOT / 'data' / 'eval' / 'chvg'
RAW = DATA / 'raw' / 'CHVG-Dataset'


def to_yolo() -> Path:
    """VOC -> YOLO labels (person only) in DATA/yolo; returns the data.yaml."""
    img_dir, lab_dir = DATA / 'yolo' / 'images' / 'val', DATA / 'yolo' / 'labels' / 'val'
    img_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for x in sorted(RAW.glob('*.xml')):
        root = ET.parse(x).getroot()
        w, h = float(root.find('size/width').text), float(root.find('size/height').text)
        lines = []
        for o in root.findall('object'):
            if o.find('name').text != 'person':
                continue
            b = o.find('bndbox')
            x1, y1, x2, y2 = (float(b.find(k).text) for k in ('xmin', 'ymin', 'xmax', 'ymax'))
            lines.append(f'0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}')
        img = x.with_suffix('.jpg')
        dst = img_dir / img.name
        if not dst.exists():
            dst.symlink_to(img)
        (lab_dir / (x.stem + '.txt')).write_text('\n'.join(lines))
        n += len(lines)
    y = DATA / 'yolo' / 'data.yaml'
    y.write_text(f"path: {DATA / 'yolo'}\ntrain: images/val\nval: images/val\nnames:\n  0: person\n")
    print('person boxes', n)
    return y


def main(weights: list[str]):
    from ultralytics import YOLO
    import torch
    y = to_yolo()
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    for wname in weights:
        wp = ROOT / 'data' / 'models' / 'workload' / wname
        m = YOLO(str(wp) if wp.exists() else wname)
        r = m.val(data=str(y), classes=[0], imgsz=640, conf=0.001, iou=0.6, device=dev, plots=True,
                  project=str(DATA / 'runs'), name=Path(wname).stem, exist_ok=True, verbose=False)
        p, rc, map50, map5095 = (float(v) for v in r.box.mean_results())
        # recall at the operating confidence Agent 1 uses (0.3), from the PR curve
        import numpy as np
        conf_grid = np.linspace(0, 1, 1000)
        rec_at = float(np.interp(0.3, conf_grid, r.box.r_curve[0])) if hasattr(r.box, 'r_curve') and len(r.box.r_curve) else None
        prec_at = float(np.interp(0.3, conf_grid, r.box.p_curve[0])) if hasattr(r.box, 'p_curve') and len(r.box.p_curve) else None
        out = Path(r.save_dir)
        metrics = {'person_precision': p, 'person_recall': rc, 'person_map50': map50, 'person_map50_95': map5095,
                   'person_recall_at_conf_0_3': rec_at, 'person_precision_at_conf_0_3': prec_at}
        print(wname, {k: round(v, 3) for k, v in metrics.items() if v is not None})
        log_run('agent1-detector', f'{Path(wname).stem} on CHVG', {'weights': wname, 'dataset': 'CHVG (CC BY 4.0), 1699 images, person only',
                                                                     'imgsz': 640, 'device': dev, 'agent1_conf': 0.3},
                metrics, [out / f for f in ('PR_curve.png', 'F1_curve.png', 'confusion_matrix.png', 'val_batch0_pred.jpg', 'val_batch0_labels.jpg')],
                tags={'stage': '2-3 test and evaluate', 'component': 'detector', 'tool': 'Ultralytics validation'})


if __name__ == '__main__':
    main(sys.argv[1:] or ['yolo11m.pt', 'yolo11s.pt'])
