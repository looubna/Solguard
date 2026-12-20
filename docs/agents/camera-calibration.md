# Automatic camera calibration (no 4-point clicking)

8 November 2026. Code: `engine/workload/camreg.py`, test: `engine/workload/camreg_study.py`, unit tests:
`engine/tests/test_camreg.py`. Results: `docs/agents/camreg_results.json`.

## Words used

| Word | Meaning |
|---|---|
| **Calibration** | Knowing where a camera is, where it looks, its zoom and its lens bend, so each pixel can be placed on the site map. |
| **Pose** | The camera's position (x, y, height) and direction. |
| **Field of view (FOV)** | How wide the camera sees, in degrees; it depends on the zoom. Camera spec sheets give it. |
| **Lens bend (k1)** | Wide CCTV lenses bend straight lines; one number corrects most of it. |
| **Point cloud** | The drone survey's millions of coloured 3D points (WebODM). |
| **Render** | A picture of the point cloud as a camera at a given pose would see it. |
| **Matching** | Finding the same spots in two pictures (ALIKED finds spots, LightGlue pairs them). |
| **PnP + RANSAC** | Computes the camera pose from spots whose 3D position is known; RANSAC ignores wrong pairs. |
| **Ground error** | How far a point on the ground lands from where it really is, in metres. |

## How it works

| Step | What | Who does it |
|---|---|---|
| 1 | The drone point cloud is thinned to 6 million points and cached for the site | Geometry |
| 2 | The camera's picture is compared with renders from candidate positions: around a pin the user drops (4 heights × 12 directions × 3 tilts = 144 views), or along the site boundary when there is no pin (about 380 views) | Geometry |
| 3 | Spots are matched between the picture and each render (ALIKED + LightGlue) | ML |
| 4 | The best views give 2D–3D pairs (the render's depth gives each matched spot its 3D position) → PnP + RANSAC, trying several zooms; zoom and lens bend refined on the good pairs | Geometry |
| 5 | Refined twice at full picture size: render from the found camera, match, solve again | ML + geometry |
| 6 | Safety checks (below); the camera picture is shown with the 3D model's outlines drawn over it; the user presses **Use this calibration** or calibrates by hand | Rules + person |
| 7 | Worker positions: each foot pixel becomes a ray from the camera that stops where it meets the terrain model (slopes and level changes included), instead of the flat-ground 4-point link | Geometry |

**Safety checks.** The result is marked **weak**, not used automatically, when:
- fewer than 40 matching points;
- the fitting error on the ground is above 1 m;
- another camera position more than 5 m away still fits with at least 60 % as many points after the same refinement (ambiguous: drop a pin);
- the matched points are all at similar distances and no field of view was given (zoom and distance can trade off);
- the camera is less than 0.5 m or more than 80 m above the ground.

If nothing matches, it says so (failed) and suggests a pin or the 4-point clicking.

**Licences:** kornia (Apache-2.0), ALIKED (BSD-3), LightGlue weights (Apache-2.0). SuperPoint is not used: its weights are
for non-commercial research only.

## Test with known answers

**Why synthetic pictures.** The test site has no camera that films it: its two calibrated cameras (cam3, cam9) were set
up with downloaded construction videos.

**The test pictures:**
- Camera pictures are rendered from the site's own drone model at known positions (5–16 m high, 76–90° FOV, lens bend up to −0.15).
- They use a different sample of points from the one used for matching.
- Light, colour, blur, noise and JPEG compression are changed.
- Each is calibrated with a pin dropped 5 m from the camera, and without a pin.

| Camera | Height | With pin: result | Ground error | Without pin: result | Ground error |
|---|---|---|---|---|---|
| 0 | 9.0 m | weak (zoom uncertain) | 0.07 m | weak (zoom uncertain) | 0.13 m |
| 1 | 15.9 m | weak (ambiguous) | 0.32 m | weak (ambiguous) | 0.28 m |
| 2 | 5.5 m | **ok** | **1.19 m** | ok | 0.25 m |
| 3 | 11.3 m | ok | 0.19 m | weak (19 points) | 0.65 m |
| 4 | 10.8 m | ok | 0.08 m | ok | 0.08 m |
| 5 | 10.8 m | ok | 0.36 m | ok | 0.07 m |

**Overall:**
- 7 of 12 passed. 6 of them were within 0.36 m on the ground; one (camera 2 with pin) was 1.19 m off, with its zoom 7° wrong.
- None failed outright.
- Of the 5 marked weak, 4 were in fact right (0.07–0.32 m): the checks are cautious.
- **The method's own error estimate is not the true error** (it reported 0.06–0.48 m). It measures how well the
  points fit, not whether the zoom is right.
- **Time:** about 1.5 min with a pin and 4 min without one, on the Mac.

**Giving the field of view removes the zoom problem.** On the app test camera with a pin:
- with the field of view entered: 0.13–0.2 m from the true position, 0.10–0.11 m on the ground;
- without it: 0.56–0.75 m and 0.37–0.48 m;
- in one run without it, the result was 6.6 m off (wrong zoom). The ambiguity check marked it weak.

**Check in the app** (Workers → Site cameras → Calibrate automatically), on a test camera made from a rendered view, later
removed:
- With the field of view and a pin: "Camera found: about ±0.28 m on the ground, 122 matching points".
- After **Use this calibration**, the camera shows "✓ on the site map (±0.28 m, automatic)".
- Foot points land 5–14 cm from where the true camera puts them.
- The engine places workers with the camera pose.

## Recommended use

1. Upload a clip from the camera (this saves its picture), then **Calibrate automatically**.
2. **Enter the field of view from the camera's spec sheet** and **drop a pin** where the camera hangs. These are the two
   things that make it reliable.
3. **Check the overlay:** the yellow model outlines must sit on the buildings, fences and ground edges. If not, search
   again or calibrate by hand (the 4-point clicking stays available).

## Limits

- **Synthetic test only.** The pictures come from the same drone survey as the model: same colours, same day, no site
  changes. Real CCTV pictures (other light, season, new structures) will match less well. A real camera of a modelled
  site is the next test.
- **The site changes.** When the site no longer looks like the drone model, matching fails or weakens: re-fly the
  drone, then recalibrate.
- **Absolute position on Earth** is as good as the drone survey's georeferencing (RTK/PPK or ground control points
  recommended). Positions relative to the heat map are not affected, since both come from the same model.
- **Speed:** minutes per camera on the Mac. This is fine once per camera, not for moving (PTZ) cameras.
