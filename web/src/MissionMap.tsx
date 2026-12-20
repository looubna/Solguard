import L from './leafletGlobal'
import '@geoman-io/leaflet-geoman-free'
import '@geoman-io/leaflet-geoman-free/dist/leaflet-geoman.css'
import 'leaflet/dist/leaflet.css'
import { useEffect, useRef } from 'react'
import { api, type FlightResult, type Mission } from './api'
import { useT } from './lang'

export type DrawMode = 'boundary' | 'restricted' | 'inspect' | 'takeoff' | null
export type MapLayers = { lines: boolean; photos: boolean; gaps: boolean }
/** After the flight: the photos taken (sharp / flagged), planned photos with none near them, and the gaps left. */
export type PhotoCheck = { taken: { lat: number; lon: number; name: string; flagged: boolean }[]; missing: [number, number][]; gaps: GeoJSON.Geometry | null }

/** One colour per battery, so the operator sees which part of the site each mission file flies. */
export const SORTIE = ['#38bdf8', '#a78bfa', '#f472b6', '#facc15', '#34d399', '#fb923c', '#60a5fa', '#e879f9']
const SITE = '#38bdf8', NOFLY = '#ef4444', INSPECT = '#f59e0b', GAP = '#ef4444', FLOWN = '#f8fafc', OK = '#22c55e', WARN = '#f59e0b'

/** The drone mission on the site: boundary, no-fly and inspection areas, take-off point, flight lines with their
 * direction, photo positions (coloured by battery, tilted photos with the camera direction) and the coverage gaps. */
export function MissionMap({ siteId, boundary, home, restricted, inspect, takeoff, mission, layers, drawing, onDrawn, check, drone, flown, focus, place, fit }: {
  siteId: string | null; home?: GeoJSON.Feature | null; boundary: GeoJSON.Feature | null; restricted: GeoJSON.Feature[]; inspect: GeoJSON.Feature[]
  takeoff: [number, number] | null; mission: Mission | null; layers: MapLayers; drawing: DrawMode; check?: PhotoCheck | null
  drone?: { lat: number; lon: number; heading: number; sim: boolean } | null
  /** A checked flight: flown path (solid), waypoints reached, photos triggered and how far from the plan. */
  flown?: FlightResult | null; focus?: { lat: number; lon: number; n: number } | null
  place?: { lat: number; lon: number; n: number } | null   // a searched location: zoom to the neighbourhood
  fit?: { b: [number, number, number, number]; n: number } | null   // zoom to an extent (west, south, east, north)
  onDrawn: (mode: Exclude<DrawMode, null>, value: GeoJSON.Feature | [number, number] | null) => void
}) {
  const { t } = useT()
  const el = useRef<HTMLDivElement>(null)
  const map = useRef<L.Map | null>(null)
  const g = useRef<{ ortho?: L.ImageOverlay; areas?: L.LayerGroup; plan?: L.LayerGroup; check?: L.LayerGroup; drone?: L.Marker; flown?: L.LayerGroup; focus?: L.CircleMarker; place?: L.CircleMarker }>({})
  const fitted = useRef('')

  useEffect(() => {
    const mp = L.map(el.current!, { zoomControl: false, attributionControl: false, maxZoom: 21 }).setView([25.2, 55.3], 3)
    L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}', { maxZoom: 21, maxNativeZoom: 19 }).addTo(mp)
    L.control.zoom({ position: 'bottomright' }).addTo(mp)
    L.control.scale({ imperial: false, position: 'bottomleft' }).addTo(mp)
    mp.createPane('ortho').style.zIndex = '350'
    map.current = mp
    fitted.current = ''   // a new map (React may mount twice) has not been fitted yet
    const ro = new ResizeObserver(() => mp.invalidateSize())
    ro.observe(el.current!)
    return () => { ro.disconnect(); mp.remove(); map.current = null }
  }, [])

  useEffect(() => {  // the site's own drone photo under the plan
    const mp = map.current!
    g.current.ortho?.remove()
    g.current.ortho = undefined
    let gone = false
    if (siteId) api.orthoBounds(siteId).then((b) => { if (!gone) g.current.ortho = L.imageOverlay(api.orthoUrl(siteId), b, { pane: 'ortho', interactive: false }).addTo(mp) }).catch(() => undefined)
    return () => { gone = true }
  }, [siteId])

  useEffect(() => {  // site, no-fly and inspection areas, take-off point
    const mp = map.current!
    g.current.areas?.remove()
    const lg = L.layerGroup().addTo(mp)
    g.current.areas = lg
    if (boundary) {
      const b = L.geoJSON(boundary, { style: { color: SITE, weight: 2.5, fillOpacity: 0.06 }, interactive: false }).addTo(lg)
      const key = JSON.stringify(boundary.geometry)
      if (fitted.current !== key) {   // after layout, so the map knows its real size
        fitted.current = key
        setTimeout(() => { if (map.current !== mp) return; mp.invalidateSize(); mp.fitBounds(b.getBounds(), { padding: [40, 40], maxZoom: 19 }) }, 50)
      }
    } else if (home && !fitted.current) {   // nothing drawn yet: start on the open site, not the world
      fitted.current = 'home'
      const hb = L.geoJSON(home).getBounds()
      if (hb.isValid()) setTimeout(() => { if (map.current !== mp) return; mp.invalidateSize(); mp.fitBounds(hb, { padding: [60, 60], maxZoom: 17 }) }, 50)
    }
    for (const f of restricted) L.geoJSON(f, { style: { color: NOFLY, weight: 2, dashArray: '6 4', fillColor: NOFLY, fillOpacity: 0.18 } })
      .bindTooltip(t('No-fly area'), { sticky: true }).addTo(lg)
    for (const f of inspect) L.geoJSON(f, { style: { color: INSPECT, weight: 2, fillColor: INSPECT, fillOpacity: 0.15 } })
      .bindTooltip(t('Area to inspect'), { sticky: true }).addTo(lg)
    const to = takeoff ?? mission?.takeoff
    if (to) L.marker([to[1], to[0]], { icon: L.divIcon({ className: 'ov-tag', html: '<span class="takeoff">H</span>', iconSize: undefined }) })
      .bindTooltip(takeoff ? t('Take-off point') : t('Take-off point (site centre; click "Set take-off point" to move it)')).addTo(lg)
  }, [boundary, restricted, inspect, takeoff, mission?.takeoff, t])

  useEffect(() => {  // the mission
    const mp = map.current!
    g.current.plan?.remove()
    if (!mission) return
    const lg = L.layerGroup().addTo(mp)
    g.current.plan = lg
    if (layers.gaps && mission.coverage.gaps) L.geoJSON(mission.coverage.gaps as GeoJSON.Geometry, { style: { color: GAP, weight: 1, fillColor: GAP, fillOpacity: 0.35 }, interactive: false }).addTo(lg)
    const sortieOf = (i: number) => mission.sorties.findIndex((s) => i >= s.first && i <= s.last)
    if (layers.lines) {
      // the path in flying order, one colour per battery, with an arrow on each line
      for (const s of mission.sorties) {
        const pts = mission.photos.slice(s.first, s.last + 1)
        // straight-down segments solid, tilted-camera segments dotted (planned = dashed once a flown path is shown)
        let run: typeof pts = []
        const draw = (r: typeof pts) => r.length > 1 && L.polyline(r.map((p) => [p.lat, p.lon] as [number, number]), {
          color: SORTIE[s.index % SORTIE.length], weight: r[0].pitch === -90 ? 2 : 2.5, opacity: 0.9, interactive: false, lineCap: 'round',
          dashArray: flown ? '6 6' : r[0].pitch === -90 ? undefined : '1 6' }).addTo(lg)
        pts.forEach((p) => { if (run.length && run[run.length - 1].pitch !== p.pitch) { draw(run); run = [] } run.push(p) })
        draw(run)
      }
      const seen = new Set<string>()
      mission.photos.forEach((p, i) => {
        const k = `${p.pass}-${p.line}`
        const next = mission.photos[i + 1]
        if (seen.has(k) || !next || `${next.pass}-${next.line}` !== k) return
        const line = mission.photos.filter((q) => q.pass === p.pass && q.line === p.line)
        const mid = line[Math.floor(line.length / 2)]
        seen.add(k)
        L.marker([mid.lat, mid.lon], { interactive: false, icon: L.divIcon({ className: 'flight-arrow', iconSize: [14, 14],
          html: `<span style="transform:rotate(${p.heading}deg);color:${SORTIE[sortieOf(i) % SORTIE.length]}"><svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M12 3l7 16-7-4-7 4z"/></svg></span>` }) }).addTo(lg)
      })
    }
    if (layers.photos) {
      mission.photos.forEach((p, i) => {
        const c = SORTIE[sortieOf(i) % SORTIE.length]
        L.circleMarker([p.lat, p.lon], { radius: 3, weight: 1, color: '#0b1220', fillColor: c, fillOpacity: 1 })
          .bindTooltip(`${t('Photo {n}', { n: i + 1 })} · ${t('{m} m above take-off', { m: p.rel })} · ${p.pitch === -90 ? t('camera straight down') : t('camera tilted {d}°', { d: 90 + p.pitch })}`)
          .addTo(lg)
        if (p.pitch !== -90) {   // which way the tilted camera looks
          const r = Math.PI * p.heading / 180, d = 0.00006
          L.polyline([[p.lat, p.lon], [p.lat + d * Math.cos(r), p.lon + d * Math.sin(r) / Math.cos(p.lat * Math.PI / 180)]], { color: c, weight: 1.5, interactive: false }).addTo(lg)
        }
      })
    }
  }, [mission, layers, !!flown])  // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {  // a checked flight: what the drone really did
    const mp = map.current!
    g.current.flown?.remove()
    g.current.flown = undefined
    if (!flown) return
    const lg = L.layerGroup().addTo(mp)
    g.current.flown = lg
    if (flown.track.length > 1) L.polyline(flown.track.map((p) => [p[0], p[1]] as [number, number]), { color: FLOWN, weight: 2.5, opacity: 0.95 })
      .bindTooltip(t('Flown path')).addTo(lg)
    for (const w of flown.waypoints) L.circleMarker([w.lat, w.lon], { radius: 7, weight: 1.5, color: w.reached ? OK : GAP, fillOpacity: 0 })
      .bindTooltip(w.reached ? t('Waypoint {n}: reached', { n: w.i }) + (w.devM != null ? ` · ${w.devM} m` : '') : t('Waypoint {n}: not reached', { n: w.i })).addTo(lg)
    for (const r of flown.triggers) {
      if (!r.matched) {
        L.circleMarker([r.lat, r.lon], { radius: 6, weight: 2, color: GAP, dashArray: '3 3', fillOpacity: 0 }).bindTooltip(t('Photo {n}: not triggered', { n: r.i })).addTo(lg)
        continue
      }
      const far = (r.devM ?? 0) > 2
      L.polyline([[r.lat, r.lon], [r.execLat!, r.execLon!]], { color: far ? WARN : OK, weight: 1.5, interactive: false }).addTo(lg)
      L.circleMarker([r.execLat!, r.execLon!], { radius: 3.5, weight: 1, color: '#0b1220', fillColor: far ? WARN : OK, fillOpacity: 1 })
        .bindTooltip(t('Photo {n}: triggered {m} m from the planned point', { n: r.i, m: r.devM!.toFixed(1) })).addTo(lg)
    }
    for (const x of flown.extraTriggers) L.circleMarker([x.lat, x.lon], { radius: 4, weight: 1, color: '#0b1220', fillColor: GAP, fillOpacity: 1 })
      .bindTooltip(t('Trigger {n}: not planned', { n: x.trigger })).addTo(lg)
  }, [flown, t])

  useEffect(() => {  // a place found with the search box: zoom in so the site can be drawn
    const mp = map.current!
    g.current.place?.remove()
    if (!place) return
    mp.flyTo([place.lat, place.lon], 17, { duration: 0.8 })
    g.current.place = L.circleMarker([place.lat, place.lon], { radius: 7, weight: 2, color: '#fafafa', fillColor: '#3b82f6', fillOpacity: 1, interactive: false }).addTo(mp)
  }, [place?.n])  // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {  // one waypoint or photo chosen in the list
    const mp = map.current!
    g.current.focus?.remove()
    if (!focus) return
    mp.flyTo([focus.lat, focus.lon], Math.max(mp.getZoom(), 19), { duration: 0.6 })
    g.current.focus = L.circleMarker([focus.lat, focus.lon], { radius: 12, weight: 2.5, color: '#fafafa', fillOpacity: 0, interactive: false }).addTo(mp)
  }, [focus?.n])  // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {  // the connected drone (or the simulator), live
    const mp = map.current!
    if (!drone) { g.current.drone?.remove(); g.current.drone = undefined; return }
    const html = `<span class="live-drone${drone.sim ? ' sim' : ''}" style="transform:rotate(${drone.heading}deg)"><svg width="22" height="22" viewBox="0 0 24 24" fill="currentColor" stroke="#0b1220" stroke-width="1.5" aria-hidden="true"><path d="M12 2l8 19-8-5-8 5z"/></svg></span>`
    if (!g.current.drone) g.current.drone = L.marker([drone.lat, drone.lon], { interactive: false, zIndexOffset: 1000, icon: L.divIcon({ className: 'flight-arrow', html, iconSize: [24, 24] }) }).addTo(mp)
    else { g.current.drone.setLatLng([drone.lat, drone.lon]); g.current.drone.setIcon(L.divIcon({ className: 'flight-arrow', html, iconSize: [24, 24] })) }
  }, [drone?.lat, drone?.lon, drone?.heading, drone?.sim])  // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {  // the photo check after the flight
    const mp = map.current!
    g.current.check?.remove()
    if (!check) return
    const lg = L.layerGroup().addTo(mp)
    g.current.check = lg
    if (check.gaps) L.geoJSON(check.gaps, { style: { color: GAP, weight: 1, fillColor: GAP, fillOpacity: 0.35 }, interactive: false }).addTo(lg)
    for (const [lon, lat] of check.missing) L.circleMarker([lat, lon], { radius: 6, weight: 2, color: GAP, fillOpacity: 0 }).bindTooltip(t('Planned photo not taken')).addTo(lg)
    for (const p of check.taken) L.circleMarker([p.lat, p.lon], { radius: 4, weight: 1, color: '#0b1220', fillColor: p.flagged ? '#f59e0b' : '#22c55e', fillOpacity: 1 })
      .bindTooltip(p.flagged ? t('{n}: needs a look', { n: p.name }) : p.name).addTo(lg)
  }, [check, t])

  const photoKey = check?.taken.length ? `${check.taken.length}:${check.taken[0].lat}` : ''
  useEffect(() => {  // new photos: show where they were taken (not the world map)
    if (!photoKey || !check) return
    const b = L.latLngBounds(check.taken.map((p) => [p.lat, p.lon] as [number, number]))
    if (b.isValid()) map.current!.fitBounds(b, { padding: [50, 50], maxZoom: 19 })
  }, [photoKey])  // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!fit) return
    const [w, s, e, n] = fit.b
    map.current!.fitBounds([[s, w], [n, e]], { padding: [40, 40], maxZoom: 19 })
  }, [fit?.n])  // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {  // drawing: an area (boundary / no-fly / inspect) or the take-off point
    const mp = map.current!
    if (!drawing) return
    let done = false
    if (drawing === 'takeoff') {
      mp.getContainer().style.cursor = 'crosshair'
      const pick = (e: L.LeafletMouseEvent) => { done = true; onDrawn('takeoff', [+e.latlng.lng.toFixed(7), +e.latlng.lat.toFixed(7)]) }
      mp.once('click', pick)
      return () => { mp.off('click', pick); mp.getContainer().style.cursor = '' }
    }
    mp.pm.enableDraw('Polygon', { snappable: false, pathOptions: { color: drawing === 'restricted' ? NOFLY : drawing === 'inspect' ? INSPECT : SITE } })
    const made = (e: { layer: L.Layer }) => {
      done = true
      const f = (e.layer as L.Polygon).toGeoJSON() as GeoJSON.Feature
      mp.removeLayer(e.layer)
      onDrawn(drawing, f)
    }
    mp.once('pm:create', made)
    return () => { mp.off('pm:create', made); if (!done) mp.pm.disableDraw() }
  }, [drawing, onDrawn])

  return (
    <div className="relative h-full min-h-[420px] overflow-hidden rounded-xl border border-solid border-line">
      <div ref={el} className="absolute inset-0" />
      {mission && !drawing && (
        <div className="absolute start-3 top-3 z-[500] grid gap-1 rounded-lg bg-[rgba(5,18,38,.88)] px-3 py-2 text-meta text-white" aria-label={t('Map key')}>
          <span className="flex items-center gap-2"><svg width="26" height="6" aria-hidden><line x1="1" y1="3" x2="25" y2="3" stroke="#38bdf8" strokeWidth="2" /></svg>{t('Straight-down photos')}</span>
          {mission.photos.some((p) => p.pitch !== -90) && <span className="flex items-center gap-2"><svg width="26" height="6" aria-hidden><line x1="2" y1="3" x2="25" y2="3" stroke="#38bdf8" strokeWidth="2.5" strokeDasharray="1 6" strokeLinecap="round" /></svg>{t('Tilted photos')}</span>}
          <span className="flex items-center gap-2"><svg width="26" height="8" aria-hidden><circle cx="13" cy="4" r="3" fill="#38bdf8" stroke="#0b1220" /></svg>{t('Photo position')}</span>
          <span className="flex items-center gap-2"><span className="takeoff !static">H</span>{t('Take-off point')}</span>
          {mission.sorties.length > 1 && <small className="text-white/75">{t('One colour per battery')}</small>}
        </div>
      )}
      {drawing && (
        <div className="absolute start-3 top-3 z-[500] rounded-lg bg-[rgba(5,18,38,.88)] px-3 py-2 text-body text-white">
          {drawing === 'takeoff' ? t('Click where the drone takes off.') : t('Click the corners on the map; click the first corner again to finish.')}
        </div>
      )}
    </div>
  )
}
