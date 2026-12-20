import L from './leafletGlobal'
import '@geoman-io/leaflet-geoman-free'
import '@geoman-io/leaflet-geoman-free/dist/leaflet-geoman.css'
import 'leaflet/dist/leaflet.css'
import { useEffect, useRef } from 'react'
import { hull } from './geo'
import { api, type Analysis, type Control, type Field } from './api'
import { CAT_COLOR, CAT_INK, CAT_LABEL } from './colors'
import type { Lang } from './i18n'
import { engineText, tx } from './lang'

export const mapRef: { current: L.Map | null } = { current: null }

/** Let the New-analysis dialog draw a site boundary on the main map. Resolves with the polygon. */
export function drawBoundary(): Promise<GeoJSON.Feature> {
  const map = mapRef.current!
  return new Promise((resolve) => {
    map.pm.enableDraw('Polygon', { snappable: false })
    map.once('pm:create', (e: { layer: L.Layer }) => {
      const f = (e.layer as L.Polygon).toGeoJSON() as GeoJSON.Feature
      map.removeLayer(e.layer)
      resolve(f)
    })
  })
}

let areaLayer: L.LayerGroup | null = null
/** Where the drone photos are (a dot per photo and their outline), so the boundary can be drawn on the right spot
 * even when the background imagery is newer or older than the flight. Clicking a dot shows that photo. */
export function showPhotoArea(up: { points: [number, number, string][]; photo: (name: string) => string } | null) {
  areaLayer?.remove()
  areaLayer = null
  const map = mapRef.current
  if (!map || !up?.points.length) return
  areaLayer = L.layerGroup().addTo(map)
  const ring = hull(up.points.map(([la, lo]) => [la, lo]))
  if (ring.length) {
    L.polygon(ring.map(([lo, la]) => [la, lo] as [number, number]), { color: '#f2d33a', weight: 2, fillOpacity: 0.08, interactive: false })
      .bindTooltip(tx('Your photos (click a dot to see it)'), { permanent: true, direction: 'center', className: 'area-label', interactive: false }).addTo(areaLayer)
  }
  for (const [la, lo, name] of up.points) {
    L.circleMarker([la, lo], { radius: 7, color: '#16222d', weight: 1.5, fillColor: '#f2d33a', fillOpacity: 0.95, bubblingMouseEvents: false })
      .bindPopup(`<img class="photo-pop" src="${up.photo(name)}" alt="${tx('Drone photo')} ${name}"><div class="coords">${name}</div>`, { maxWidth: 340 })
      .addTo(areaLayer)
  }
}

const zoneLayers = new Map<number, L.Polygon>()
let coolLayer: L.FeatureGroup | null = null
const controlLayers: { c: Control; layer: L.Marker | L.Rectangle }[] = []
let ring: L.CircleMarker | null = null

let resultsShown = true   // the heat zones and action pins (hidden on the Digital Twin, which shows the model only)
const results: L.LayerGroup[] = []
/** Show or hide the heat results (zones, actions) on the map, keeping the site outline. */
export function showResults(v: boolean) {
  resultsShown = v
  const map = mapRef.current
  if (!map) return
  for (const g of results) (v ? g.addTo(map) : g.remove())
}

let pendingFit: L.LatLngBounds | null = null   // a site opened while the map was hidden: zoom to it when shown

/** The map became visible again (another page was in front): resize it and zoom to the site opened meanwhile. */
export function mapShown() {
  const map = mapRef.current
  if (!map) return
  map.invalidateSize()
  if (pendingFit && map.getSize().x > 0) {
    map.fitBounds(pendingFit, { padding: [40, 40] })
    pendingFit = null
  }
}

/** Show all cool areas (where people can recover) on the map. */
export function showCool() {
  if (coolLayer && mapRef.current && coolLayer.getLayers().length) mapRef.current.fitBounds(coolLayer.getBounds(), { padding: [60, 60], maxZoom: 19 })
}

/** Fly to a risk zone and show its label (Alerts and Zones links; works on every click). */
export function showZone(id: number) {
  const p = zoneLayers.get(id)
  if (p && mapRef.current) {
    mapRef.current.fitBounds(p.getBounds(), { padding: [60, 60], maxZoom: 20 })
    p.openTooltip()
  }
}

/** Fly to a recommended control (shade, rest point, sensor), open its pin and ring it for a moment. */
export function showControl(c: Control) {
  const map = mapRef.current
  if (!map || !c.where) return
  const at: [number, number] = [c.where.lat, c.where.lng]
  map.setView(at, Math.max(map.getZoom(), 19))
  controlLayers.find((x) => x.c === c)?.layer.openPopup()
  ring?.remove()
  ring = L.circleMarker(at, { radius: 26, color: '#f2d33a', weight: 3, fill: false, interactive: false, className: 'focus-ring' }).addTo(map)
  const r = ring
  setTimeout(() => r.remove(), 2500)
}

const ICON: Record<Control['kind'], string> = { shade: '▦', rest: 'R', sensor: 'S', schedule: '' }

interface Props {
  analysis: Analysis | null; field: Field; hour: string | null; draft?: GeoJSON.Feature | null; lang: Lang
  live?: string | null  // version of the live simulation to show instead of the hour (its run time)
  onAddShade: (c: Control) => void; onRemoveShade: (i: number) => void
}

export function HeatMap({ analysis, field, hour, draft, lang, live, onAddShade, onRemoveShade }: Props) {
  const el = useRef<HTMLDivElement>(null)
  const layers = useRef<{ ortho?: L.ImageOverlay; heat?: L.ImageOverlay; zones?: L.LayerGroup; controls?: L.LayerGroup; site?: L.GeoJSON; draft?: L.GeoJSON }>({})

  useEffect(() => {
    const map = L.map(el.current!, { zoomControl: true, attributionControl: true, maxZoom: 21 }).setView([20, 0], 2)
    L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}', {
      maxZoom: 21, maxNativeZoom: 19, attribution: 'Imagery © Esri, Maxar, Earthstar Geographics',
    }).addTo(map)
    map.createPane('ortho').style.zIndex = '350'
    map.createPane('heat').style.zIndex = '360'
    map.pm.setGlobalOptions({ pathOptions: { color: '#2f7de1', weight: 2, dashArray: '6 4', fillOpacity: 0 } })
    mapRef.current = map
    return () => { map.remove(); mapRef.current = null }
  }, [])

  // site photo (orthophoto from WebODM) and the outline of the site
  useEffect(() => {
    const map = mapRef.current
    if (!map) return
    layers.current.ortho?.remove()
    if (!analysis) return
    let gone = false
    api.orthoBounds(analysis.id).then((b) => {
      if (gone) return
      layers.current.ortho = L.imageOverlay(api.orthoUrl(analysis.id), b, { pane: 'ortho', interactive: false }).addTo(map)
    }).catch(() => undefined)
    const site = L.geoJSON(analysis.boundary).getBounds()
    if (map.getSize().x > 0) { map.fitBounds(site, { padding: [40, 40] }); pendingFit = null }
    else pendingFit = site   // hidden behind another page: zooming now would leave it on the world view
    return () => { gone = true }
  }, [analysis?.id])

  // the heat layer for the selected hour (images rendered by the engine in Web Mercator, so they line up exactly)
  useEffect(() => {
    const map = mapRef.current
    if (!map) return
    if (!analysis || !hour) {  // nothing to show (e.g. a new analysis is being set up)
      layers.current.heat?.remove()
      layers.current.heat = undefined
      return
    }
    const u = live ? api.nowLayerUrl(analysis.id, field, live) : api.layerUrl(analysis.id, field, hour)
    const old = layers.current.heat
    const next = L.imageOverlay(u, analysis.bounds, { pane: 'heat', opacity: field === 'shade' ? 1 : 0.78, className: 'pixelated', interactive: false })
    next.once('load', () => old && old !== next && old.remove())
    next.addTo(map)
    layers.current.heat = next
  }, [analysis?.id, field, hour, live])

  // risk zones + recommended controls
  useEffect(() => {
    const map = mapRef.current
    if (!map) return
    layers.current.zones?.remove()
    layers.current.controls?.remove()
    layers.current.site?.remove()
    zoneLayers.clear()
    controlLayers.length = 0
    if (!analysis) return
    const zg = L.layerGroup()
    if (resultsShown) zg.addTo(map)
    const site = L.geoJSON(analysis.boundary, { style: { color: '#ffffff', weight: 2, dashArray: '6 4', fill: false }, interactive: false })
    site.addTo(map)   // the outline stays on every page
    layers.current.site = site
    for (const z of analysis.zones) {
      const poly = L.polygon(z.ring.map(([lng, lat]) => [lat, lng] as [number, number]), {
        color: CAT_COLOR[z.category], weight: 2.5, fillOpacity: 0.06, fill: true,
      }).bindTooltip(`<b>${engineText(z.label)}</b> · ${CAT_LABEL[z.category]}<br>${tx('peak {v} °C at {t}', { v: z.peakWbgt, t: z.peakTime })}`, { sticky: true })
      zg.addLayer(poly)
      zoneLayers.set(z.id, poly)
      zg.addLayer(L.marker([z.centroid.lat, z.centroid.lng], {
        interactive: false,
        icon: L.divIcon({ className: 'zone-badge', html: `<span style="background:${CAT_COLOR[z.category]};color:${CAT_INK[z.category]}">${z.label.replace('Zone ', '')}</span>`, iconSize: [26, 26] }),
      }))
    }
    // cool areas: ground shaded through the hot hours, where people can recover
    const cool = L.featureGroup()
    for (const c of analysis.coolAreas ?? []) {
      cool.addLayer(L.polygon(c.ring.map(([lng, lat]) => [lat, lng] as [number, number]), { color: '#1f78b4', weight: 1.5, fillColor: '#5ab4e6', fillOpacity: 0.45, className: 'cool-area' })
        .bindTooltip(`<b>${tx('Cool area')}</b> · ${c.areaM2} m²<br>${tx('shaded {p} % of the hot hours', { p: c.shadePct })}${c.coolerC ? ` · ${tx('{d} °C WBGT cooler than in the sun', { d: c.coolerC.toFixed(1) })}` : ''}`, { sticky: true }))
    }
    zg.addLayer(cool)
    coolLayer = cool
    layers.current.zones = zg
    const cg = L.layerGroup()
    if (resultsShown) cg.addTo(map)
    for (const c of analysis.controls) {
      if (!c.where) continue
      if (c.kind === 'shade' && c.sizeM) {
        const d = c.sizeM / 2 / 111320, dl = c.sizeM / 2 / (111320 * Math.cos((c.where.lat * Math.PI) / 180))
        const sq = L.rectangle([[c.where.lat - d, c.where.lng - dl], [c.where.lat + d, c.where.lng + dl]],
          c.added ? { color: '#0ea5e9', weight: 2, fillOpacity: 0.35 } : { color: '#38bdf8', weight: 2, dashArray: '4 3', fillOpacity: 0.15 })
        sq.bindPopup(() => {
          const div = L.DomUtil.create('div', 'pop')
          div.innerHTML = `<b>${engineText(c.title)}${c.added ? ` (${tx('added')})` : ''}</b><p>${engineText(c.effect)}</p>`
          const b = L.DomUtil.create('button', c.added ? '' : 'primary', div)
          b.textContent = c.added ? tx('Remove') : tx('Add shade and re-run')
          b.onclick = () => (map.closePopup(), c.added ? onRemoveShade(c.shadeIndex!) : onAddShade(c))
          return div
        })
        cg.addLayer(sq)
        controlLayers.push({ c, layer: sq })
      } else {
        const m = L.marker([c.where.lat, c.where.lng], {
          icon: L.divIcon({ className: `ctl-pin ${c.kind}`, html: `<span>${ICON[c.kind]}</span>`, iconSize: [22, 22] }),
          title: engineText(c.title),
        }).bindPopup(`<b>${engineText(c.title)}</b><p>${engineText(c.effect)}</p>`)
        cg.addLayer(m)
        controlLayers.push({ c, layer: m })
      }
    }
    layers.current.controls = cg
    results.length = 0
    results.push(zg, cg)
  }, [analysis, lang])

  // values where the user clicks
  useEffect(() => {
    const map = mapRef.current
    if (!map || !analysis || !hour || live) return  // values on click: the hourly maps
    const onClick = async (e: L.LeafletMouseEvent) => {
      if (map.pm.globalDrawModeEnabled()) return
      const v = await api.point(analysis.id, e.latlng.lat, e.latlng.lng, hour).catch(() => null)
      if (!v || v.wbgt == null) return
      const cat = v.category ?? 0
      L.popup().setLatLng(e.latlng).setContent(
        `<b>${hour} · WBGT ${v.wbgt.toFixed(1)} °C</b> <span class="chip" style="background:${CAT_COLOR[cat]};color:${CAT_INK[cat]}">${CAT_LABEL[cat]}</span><br>
         UTCI ${v.utci?.toFixed(1) ?? '–'} °C · ${tx('radiant')} ${v.tmrt?.toFixed(1) ?? '–'} °C · ${v.shade != null && v.shade < 0.5 ? tx('in shade') : tx('in sun')}${v.sun != null ? ` · ${Math.round(v.sun)} W/m²` : ''}<br>
         <span class="coords">${e.latlng.lat.toFixed(6)}, ${e.latlng.lng.toFixed(6)}</span>`,
      ).openOn(map)
    }
    map.on('click', onClick)
    return () => { map.off('click', onClick) }
  }, [analysis?.id, hour, lang, live])

  // fly to a zone selected in the alert feed
  // boundary being drawn for a new analysis
  useEffect(() => {
    const map = mapRef.current
    layers.current.draft?.remove()
    if (map && draft) layers.current.draft = L.geoJSON(draft, { style: { color: '#2f7de1', weight: 2, dashArray: '6 4', fillOpacity: 0.05 } }).addTo(map)
  }, [draft])

  return <div ref={el} className="map" />
}
