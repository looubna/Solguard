"""Stage 2-3 for body pose: RTMPose-m (what Agent 1 runs) on COCO val2017 person keypoints (CC BY 4.0), top-down with
the ground-truth person boxes (the usual way pose models are compared), scored with the official COCO keypoint AP.
The 95 % range of AP comes from re-drawing the images 200 times (bootstrap) on the stored per-image matches.
Run: .venv/bin/python -m workload.eval_pose [max_images]  -> MLflow experiment 'agent1-pose'
"""
import json
import sys
import time

import numpy as np

from .mlops import ROOT, log_run

COCO = ROOT / 'data' / 'eval' / 'coco'


def bootstrap_ap(ev, reps: int = 200, seed: int = 20261113) -> tuple[float, float]:
    """95 % range of keypoint AP over images re-drawn with replacement. ev: a COCOeval after evaluate(); the per-image
    matches are reused, only the summary (accumulate) is redone for each re-drawn set of images."""
    import copy
    rng = np.random.default_rng(seed)
    base_ids = list(ev._paramsEval.imgIds)
    n_i, n_a = len(base_ids), len(ev._paramsEval.areaRng)
    n_k = len(ev._paramsEval.catIds) if ev._paramsEval.useCats else 1
    aps = []
    for _ in range(reps):
        pick = rng.integers(0, n_i, n_i)
        e = copy.copy(ev)
        e.params, e._paramsEval = copy.deepcopy(ev.params), copy.deepcopy(ev._paramsEval)
        e._paramsEval.imgIds = e.params.imgIds = [base_ids[j] for j in pick]  # duplicates kept on purpose
        e.evalImgs = [ev.evalImgs[k * n_a * n_i + a * n_i + j] for k in range(n_k) for a in range(n_a) for j in pick]
        e.accumulate(p=e._paramsEval)
        prec = e.eval['precision'][:, :, 0, 0, -1]  # all IoU thresholds, recall points, person, all areas, max detections
        aps.append(float(np.mean(prec[prec > -1])))
    return float(np.percentile(aps, 2.5)), float(np.percentile(aps, 97.5))


def main(max_images: int | None = None):
    import cv2
    from pycocotools.coco import COCO as C
    from pycocotools.cocoeval import COCOeval
    from .perceive import RTMPoseEstimator
    gt = C(str(COCO / 'annotations' / 'person_keypoints_val2017.json'))
    img_ids = sorted(i for i in gt.getImgIds(catIds=[1]) if any(a['num_keypoints'] > 0 and not a['iscrowd']
                                                                  for a in gt.loadAnns(gt.getAnnIds(imgIds=i, catIds=[1]))))
    if max_images:
        img_ids = img_ids[:max_images]
    pose = RTMPoseEstimator()
    res, t0 = [], time.time()
    for n, i in enumerate(img_ids):
        anns = [a for a in gt.loadAnns(gt.getAnnIds(imgIds=i, catIds=[1])) if not a['iscrowd'] and a['num_keypoints'] > 0]
        img = cv2.imread(str(COCO / 'val2017' / gt.loadImgs(i)[0]['file_name']))
        boxes = [[a['bbox'][0], a['bbox'][1], a['bbox'][0] + a['bbox'][2], a['bbox'][1] + a['bbox'][3]] for a in anns]
        kps = pose(img, boxes)
        for k in kps:
            flat = np.c_[k[:, :2], np.full(17, 2.0)].ravel().tolist()
            res.append({'image_id': i, 'category_id': 1, 'keypoints': flat, 'score': float(np.mean(k[:, 2]))})
        if n % 500 == 0:
            print(n, len(img_ids), round(time.time() - t0), 's', flush=True)
    secs = time.time() - t0
    dt = gt.loadRes(res)
    ev = COCOeval(gt, dt, 'keypoints')
    ev.params.imgIds = img_ids
    ev.evaluate(), ev.accumulate(), ev.summarize()
    names = ['AP', 'AP50', 'AP75', 'AP_medium', 'AP_large', 'AR', 'AR50', 'AR75', 'AR_medium', 'AR_large']
    m = {f'kp_{k}': float(v) for k, v in zip(names, ev.stats)}
    m['ms_per_person'] = 1000 * secs / max(len(res), 1)
    m['kp_AP_range95'] = list(bootstrap_ap(ev))
    m['images'], m['people'] = len(img_ids), len(res)
    (COCO / 'rtmpose_detections.json').write_text(json.dumps(res))  # per-person results, so the range can be redone without the model
    out = ROOT / 'data' / 'eval' / 'coco' / 'rtmpose_results.json'
    out.write_text(json.dumps(m, indent=1))
    log_run('agent1-pose', 'RTMPose-m on COCO val2017 (GT boxes)', {'model': 'rtmpose-m body7 256x192 (rtmlib, ONNX CPU)',
                                                                    'images': len(img_ids), 'people': len(res), 'boxes': 'ground truth'},
            {k: v for k, v in m.items() if isinstance(v, (int, float))} | {'kp_AP_lo95': m['kp_AP_range95'][0], 'kp_AP_hi95': m['kp_AP_range95'][1]},
            [out], tags={'stage': '2-3', 'component': 'pose'})
    print({k: round(v, 3) for k, v in m.items()})


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
