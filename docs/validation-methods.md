# How to validate the sensor placement and the controls

Research note, 2026-10-30. Answers: "can we show the recommended WBGT sensors and controls are 99 % accurate?"

## 1. What "99 %" can and cannot mean

**It cannot mean "99 % accurate temperatures".** The instruments and the model are not that precise:
- Commercial WBGT meters differ from a reference by roughly ±1 °C or more in the field, and some read low ([Cooper et al., J Athl Train 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5759700); small-globe meters [within 1 °C, can be far worse at low wind](https://www.iris.unina.it/handle/11588/899817)). Datasheets give ±1.0–1.5 °C outdoors ([example](https://eezee.sg/product/tenmars-tm-188-heat-stress-wbgt-meter-with-dew-point-dew-wet-bulb-wet-41a7916f8a)).
- SOLWEIG's mean radiant temperature was off by about 5.6 °C on average against 763 mobile measurements in Phoenix–Tempe, and fits poorly under some trees ([ASU 2023](https://asu.elsevierpure.com/en/publications/high-resolution-thermal-exposure-and-shade-maps-for-cool-corridor), [NSF](https://par.nsf.gov/servlets/purl/10416263)). Other comparisons rate it best among common models ([HIT](https://scholar.hit.edu.cn/en/publications/comparison-and-modification-of-measurement-and-simulation-techniq/)), with a known sun/shade bias ([GMD 2026](https://gmd.copernicus.org/articles/19/1321/2026/)).

**It can mean a statistically defensible statement**, for example:

> "With 99 % confidence, at least 95 % of the work area is represented by one of the installed sensors to within ±1 °C WBGT."

That is a *coverage* claim with a *confidence level*, tested against independent measurements. The dashboard already designs for it: its sensor plan targets "X % of the site within ±tolerance of a sensor at every working hour".

## 2. How many check points are needed (exact, Clopper–Pearson, one-sided 99 % confidence)

Independent check points = places measured in addition to the installed sensors (for instance with a mobile meter), each compared with the sensor that represents it.

| Coverage you want to claim | 0 failures allowed | 1 failure | 2 failures | 5 failures |
|---|---|---|---|---|
| ≥ 90 % | 44 points | 64 | 81 | 127 |
| ≥ 95 % | **90 points** | 130 | 165 | 259 |
| ≥ 99 % | 459 points | 662 | 838 | 1307 |

"Failure" = the check point and its sensor differ by more than the tolerance. **Proving 99 % coverage needs about 460 independent comparisons with none failing.** That is feasible only with a mobile measurement campaign over several days. Claiming 95 % coverage at 99 % confidence (90 points) is realistic.

## 3. Validation protocol for the sensors

1. **Install** the recommended sensors (ISO 7243-type WBGT at 1.1 m; log every minute).
2. **Measure check points** with a reference instrument that is independent of the sensors:
   - a **mobile cart** with a black globe, aspirated air temperature/humidity and an anemometer, walked on a fixed route through all zones every hour (the MaRTy approach: [Middel & Krayenhoff 2019](https://par.nsf.gov/servlets/purl/10099415); [mobile vs model validation, NOAA](https://repository.library.noaa.gov/view/noaa/68443));
   - or **temporary extra sensors** at random points stratified by zone (random, not chosen by the model, so the test is unbiased).
3. **Compare** each check reading with its representing sensor (same time ± 1 min). Count failures (|difference| > tolerance).
4. **Leave-one-out**: remove each installed sensor in turn and predict its readings from the others (nearest/zone assignment as the dashboard does). This shows whether every sensor is needed. ([Held-out-node evaluation](https://www.alphaxiv.org/abs/2606.02038.md); [Zanchi et al.](https://expertise.unimi.it/resource/item/1371895)).
5. **Benchmark**: compare the recommended layout with an equal number of sensors placed (a) at random and (b) by an expert. The recommendation should reach the target coverage with fewer sensors ([Malings et al. 2018](https://par.nsf.gov/servlets/purl/10065498); [Yang & Bou-Zeid, fixed vs mobile](https://collaborate.princeton.edu/en/publications/designing-sensor-networks-to-resolve-spatiooral-urban-temperature/)).
6. **Several days**: at least one hot clear day, one hot cloudy day and one windy day. The best placement on one day is not guaranteed on another.

**Before going to site (simulation check, an "observing system simulation experiment")**: treat the model's own WBGT field as truth, add realistic errors (instrument ±1 °C, weather variation over many days), and test whether the recommended layout still reaches the coverage target. This tests robustness, not real-world accuracy ([OSSE for network coverage](https://vivo.colorado.edu/display/pubid_233825); [dense WBGT networks, VITO](https://meetingorganizer.copernicus.org/EGU26/EGU26-18614.html?pdf)).

## 4. Validation protocol for the controls (shade, rest areas)

1. **Paired measurement**: one WBGT meter under the installed shade and one at a matched open spot nearby (same surface, same exposure), logged together for several days. Report the mean difference with its 95 % or 99 % confidence interval.
2. **Before/after with a control site (BACI)**: measure the spot before the shade is installed and after, plus an unshaded control spot during both periods. This removes day-to-day weather differences.
3. **Compare with the dashboard's predicted reduction.** Field studies of shade over workers report WBGT reductions of about 1.7–2.2 °C under shade cloth and tarps ([Comparison of shade materials 2026](https://iro.uiowa.edu/esploro/outputs/journalArticle/Comparison-of-Shade-Materials-for-Agricultural/9985141895502771); [crop/shade study](https://iro.uiowa.edu/esploro/outputs/journalArticle/Farmworker-Relevant-Heat-Exposure-in-Different-Crop/9984738102402771)); a construction job site was measured in [Boston's B-COOL report](https://www.abettercity.org/docs-new/the%20shade%20effect%20final%20report%20march%202026.pdf). Larger predicted reductions should be treated with suspicion.
4. **Rest areas**: walking distance is geometry (checkable by tape); cooling inside a shelter is not simulated and must be measured.

## 5. What the dashboard could add to support this (not built yet)

- **Validation tab**: upload the sensor and check-point logs (CSV) → failures, coverage with its 99 % confidence bound, leave-one-out errors, bias/RMSE of the model per zone.
- **Check-point planner**: random check points stratified by zone, with the count from the table above.
- **Robustness test (OSSE)**: rerun the sensor plan over many simulated days with added noise and report how often the coverage target is still met.

## Sources

[Cooper et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5759700) · [small-globe WBGT](https://www.iris.unina.it/handle/11588/899817) · [Phoenix SOLWEIG validation](https://asu.elsevierpure.com/en/publications/high-resolution-thermal-exposure-and-shade-maps-for-cool-corridor) · [NSF version](https://par.nsf.gov/servlets/purl/10416263) · [SOLWEIG-LEB preprint](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-6123/egusphere-2026-6123.pdf) · [model comparison](https://scholar.hit.edu.cn/en/publications/comparison-and-modification-of-measurement-and-simulation-techniq/) · [GMD 2026](https://gmd.copernicus.org/articles/19/1321/2026/) · [MaRTy](https://par.nsf.gov/servlets/purl/10099415) · [NOAA validation](https://repository.library.noaa.gov/view/noaa/68443) · [Malings et al.](https://par.nsf.gov/servlets/purl/10065498) · [Yang & Bou-Zeid](https://collaborate.princeton.edu/en/publications/designing-sensor-networks-to-resolve-spatiooral-urban-temperature/) · [Zanchi et al.](https://expertise.unimi.it/resource/item/1371895) · [held-out nodes](https://www.alphaxiv.org/abs/2606.02038.md) · [OSSE coverage](https://vivo.colorado.edu/display/pubid_233825) · [VITO WBGT network](https://meetingorganizer.copernicus.org/EGU26/EGU26-18614.html?pdf) · [shade materials](https://iro.uiowa.edu/esploro/outputs/journalArticle/Comparison-of-Shade-Materials-for-Agricultural/9985141895502771) · [crop/shade](https://iro.uiowa.edu/esploro/outputs/journalArticle/Farmworker-Relevant-Heat-Exposure-in-Different-Crop/9984738102402771) · [B-COOL](https://www.abettercity.org/docs-new/the%20shade%20effect%20final%20report%20march%202026.pdf)
