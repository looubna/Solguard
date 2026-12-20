import { useEffect, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { CSS2DObject, CSS2DRenderer } from 'three/examples/jsm/renderers/CSS2DRenderer.js'
import { api, floats, type CoolArea, type Field, type Scene, type SceneValues, type Zone } from './api'
import { bands, CAT_COLOR, CAT_INK, CAT_LABEL, LEGENDS } from './colors'
import { engineText, useT } from './lang'

// ground: surface temperature from low (yellow) to high (red), as GIS land-surface-temperature maps
const SURF = ['#fff1a8', '#ffd24d', '#f9a03a', '#ef6a2a', '#d7301f'].map((c) => new THREE.Color(c))
const SUN = new THREE.Color('#f6e7c4'), SHADE = new THREE.Color('#3c4352'), NONE = new THREE.Color('#d9d4cc')
const ROOF_LOW = new THREE.Color('#f1e6da'), ROOF_HIGH = new THREE.Color('#c98068')
// bars: classes of the value people feel; Tmrt in natural-break classes (green = cool shade ... red = hottest sun)
const SUN_CLS = ['#3c4a7a', '#9a7fa0', '#f2a33a', '#fbe36a']  // sun: shade (dark blue) to full sun (bright yellow)
const COOL = '#1f78b4'

const surfColor = (t: number, out: THREE.Color) => {
  const x = Math.min(1, Math.max(0, t)) * (SURF.length - 1), i = Math.min(SURF.length - 2, Math.floor(x))
  return out.copy(SURF[i]).lerp(SURF[i + 1], x - i)
}
const fmt = (v: number) => v.toFixed(1)
/** A value in the map's colour scale (the same stops the engine paints the 2D layers with, colors.ts LEGENDS). */
function rampColor(field: Field, v: number, out: THREE.Color) {
  const s = LEGENDS[field].stops as readonly (readonly [number, string])[]
  if (v <= s[0][0]) return out.set(s[0][1])
  for (let i = 1; i < s.length; i++) {
    if (v <= s[i][0]) return out.set(s[i - 1][1]).lerp(new THREE.Color(s[i][1]), (v - s[i - 1][0]) / (s[i][0] - s[i - 1][0]))
  }
  return out.set(s[s.length - 1][1])
}

/** Classes of the bar field: bounds (upper limits) and colours, plus legend rows. */
function classes(field: Field, breaks: number[] | undefined) {
  // the same scale as the map (colors.ts bands); shade keeps its two-class sun / shade legend
  const [bounds, colors] = field === 'shade' ? [breaks ?? [], SUN_CLS.slice(4 - (breaks?.length ?? 0) - 1)]
    : [bands(field).bounds, bands(field).colors]
  const fmt = (v: number) => (Number.isInteger(v) ? String(v) : v.toFixed(1))   // as the map legend writes them
  const rows = colors.map((c, i) => ({
    color: c,
    text: i === 0 ? `< ${fmt(bounds[0] ?? 0)}` : i === bounds.length ? `> ${fmt(bounds[i - 1])}` : `${fmt(bounds[i - 1])}–${fmt(bounds[i])}`,
    name: field === 'wbgt' ? CAT_LABEL[i] : '',
  }))
  const of = (v: number) => colors[bounds.filter((b) => v >= b).length]
  return { rows: bounds.length ? rows : [{ color: colors[0], text: '', name: '' }], of }
}

/** A round length for the scale bar that is 60-140 px long at the view's centre. */
const niceLength = (mpp: number) => [1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000].find((m) => m / mpp >= 60) ?? 1000

type Ctx = { data: Scene; ground: THREE.Mesh; roofs: THREE.Mesh[]; bars: THREE.InstancedMesh; zones: THREE.Group
  ll: (lng: number, lat: number) => [number, number, number]
  /** scene x, z -> [lng, lat, ground height there] */
  inv: (x: number, z: number) => [number, number, number] }

/** 3D heat map of the site, from SOLWEIG: the ground in its surface temperature, buildings extruded from their
 * footprints with their roof temperature, and bars of the heat people feel (the timeline's value) in classes. */
/** drape: the ground coloured by the field itself (the map's colour scale) instead of surface temperature, no bars;
 * bare: no title or legend (the Overview card has its own); close: a nearer, lower aerial view that fills a wide card. */
/** A camera's view drawn as a pyramid (Camera Coverage page): apex at the mount, base at `range` metres. */
export interface Cam3D { id: string; lat: number; lon: number; heightM: number; pan: number; tilt: number; hfov: number; vfov: number; range: number; color: string; selected?: boolean; dashed?: boolean }
/** An image in Web Mercator bounds ([[south, west], [north, east]]) draped on the ground (the coverage layer). */
export interface Overlay3D { url: string; bounds: [[number, number], [number, number]] }

export function Heat3D({ id, title, field, hour, live, zones, cool, drape = false, bare = false, close = false, wheelGuard = false, cameras = [], overlay = null, onPick, bars: showBars = true }: { id: string; title: string; field: Field; hour: string | null; live: string | null; zones: Zone[]; cool: CoolArea[]; drape?: boolean; bare?: boolean; close?: boolean; wheelGuard?: boolean; cameras?: Cam3D[]
  overlay?: Overlay3D | null
  /** false: no heat bars (pages that show something else on the model) */
  bars?: boolean
  /** when set, a click on the model (ground, roof or wall) gives its position and height above the ground there */
  onPick?: ((p: { lat: number; lon: number; heightM: number }) => void) | null }) {
  const { t } = useT()
  const el = useRef<HTMLDivElement>(null)
  const compass = useRef<HTMLDivElement>(null)
  const scale = useRef<HTMLDivElement>(null)
  const ctx = useRef<Ctx | null>(null)
  const camRef = useRef<THREE.PerspectiveCamera | null>(null)
  const grid = useRef<{ surface?: Float32Array; field?: Float32Array }>({})
  const [ready, setReady] = useState(false)
  const [centre, setCentre] = useState<[number, number] | null>(null)
  const [vals, setVals] = useState<SceneValues | null>(null)
  const [msg, setMsg] = useState(t('Loading the site model…'))
  const [probe, setProbe] = useState<{ x: number; y: number; s?: number; f?: number } | null>(null)
  const [zoomHint, setZoomHint] = useState(false)

  useEffect(() => {
    const host = el.current!
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true })
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    host.appendChild(renderer.domElement)
    const labels = new CSS2DRenderer()
    labels.domElement.className = 'h3d-labels'
    host.appendChild(labels.domElement)
    const scene = new THREE.Scene()
    scene.add(new THREE.HemisphereLight(0xffffff, 0x9a9488, 1.9))
    const sun = new THREE.DirectionalLight(0xffffff, 1.5)
    sun.position.set(-0.6, 1, 0.5)
    scene.add(sun)
    const cam = new THREE.PerspectiveCamera(35, 1, 1, 20000)
    camRef.current = cam
    const controls = new OrbitControls(cam, renderer.domElement)
    controls.enableDamping = true
    controls.maxPolarAngle = Math.PI * 0.46
    // inside a scrolling page (wheelGuard) the wheel scrolls the page; ⌘/Ctrl + wheel or a trackpad pinch zooms the model
    let hintT = 0
    const onWheel = (e: WheelEvent) => {
      const zoom = e.ctrlKey || e.metaKey
      controls.enableZoom = zoom
      if (!zoom) { setZoomHint(true); clearTimeout(hintT); hintT = window.setTimeout(() => setZoomHint(false), 1400) }
    }
    if (wheelGuard) { controls.enableZoom = false; renderer.domElement.addEventListener('wheel', onWheel, { capture: true, passive: true }) }
    const resize = () => {
      const w = host.clientWidth, h = Math.max(host.clientHeight, 1)
      renderer.setSize(w, h)
      labels.setSize(w, h)
      cam.aspect = w / h
      cam.updateProjectionMatrix()
    }
    const ro = new ResizeObserver(resize)
    ro.observe(host)
    resize()
    let gone = false

    api.scene(id).then((d) => {
      if (gone) return
      const { cols, rows, cell } = d
      const g = floats(d.ground)
      const W = cols * cell, H = rows * cell
      const x = (c: number) => (c + 0.5) * cell - W / 2, z = (r: number) => (r + 0.5) * cell - H / 2

      // ground: one vertex per 1 m cell of the site and its surroundings, triangles only where all corners are shown
      const pos = new Float32Array(rows * cols * 3)
      for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
        const i = r * cols + c
        pos[i * 3] = x(c); pos[i * 3 + 1] = Number.isFinite(g[i]) ? g[i] : 0; pos[i * 3 + 2] = z(r)
      }
      const idx: number[] = []
      for (let r = 0; r < rows - 1; r++) for (let c = 0; c < cols - 1; c++) {
        const a = r * cols + c, b = a + 1, e = a + cols, f = e + 1
        if (Number.isFinite(g[a]) && Number.isFinite(g[b]) && Number.isFinite(g[e]) && Number.isFinite(g[f])) idx.push(a, e, b, b, e, f)
      }
      const geo = new THREE.BufferGeometry()
      geo.setAttribute('position', new THREE.BufferAttribute(pos, 3))
      geo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(rows * cols * 3).fill(0.85), 3))
      geo.setIndex(new THREE.BufferAttribute(new Uint32Array(idx), 1))
      geo.computeVertexNormals()
      const ground = new THREE.Mesh(geo, new THREE.MeshLambertMaterial({ vertexColors: true }))
      scene.add(ground)

      // buildings: footprints extruded to their height (shape in x, -z so that it stands up after turning)
      const roofs = d.buildings.map((b) => {
        const s = new THREE.Shape(b.ring.map(([bx, bz]) => new THREE.Vector2(bx, -bz)))
        const m = new THREE.Mesh(new THREE.ExtrudeGeometry(s, { depth: b.height, bevelEnabled: false }).rotateX(-Math.PI / 2),
          new THREE.MeshLambertMaterial({ color: ROOF_LOW }))
        m.position.y = b.base
        scene.add(m)
        const edges = new THREE.LineSegments(new THREE.EdgesGeometry(m.geometry, 30), new THREE.LineBasicMaterial({ color: '#7a5a4a', transparent: true, opacity: 0.35 }))
        m.add(edges)
        return m
      })

      // trees (vegetation canopy model)
      if (d.trees.length) {
        const crowns = new THREE.InstancedMesh(new THREE.SphereGeometry(0.5, 10, 8), new THREE.MeshLambertMaterial({ color: '#4f8a3f' }), d.trees.length)
        const m = new THREE.Matrix4()
        d.trees.forEach(([tx, tz, ty, th], i) => {  // a crown about a third as wide as the tree is tall, on the upper two thirds
          const w = Math.min(10, Math.max(3, th * 0.6)), ch = th * 0.65
          crowns.setMatrixAt(i, m.makeScale(w, ch, w).setPosition(tx, ty + th - ch / 2, tz))
        })
        scene.add(crowns)
      }

      // bars on a regular grid of open ground: thin, about as tall as a one-storey building
      const bh = Math.max(4, d.barStep * 0.9), bw = Math.max(0.5, d.barStep * 0.14)
      const bars = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1).translate(0, 0.5, 0), new THREE.MeshLambertMaterial(), Math.max(1, d.bars.length))
      const m = new THREE.Matrix4(), white = new THREE.Color('#ffffff')
      d.bars.forEach(([bx, bz, by], i) => { bars.setMatrixAt(i, m.makeScale(bw, bh, bw).setPosition(bx, by, bz)); bars.setColorAt(i, white) })
      bars.count = d.bars.length
      scene.add(bars)

      for (const ring of d.outline) {
        const pts = ring.map(([ox, oz]) => {
          const c = Math.min(cols - 1, Math.max(0, Math.round((ox + W / 2) / cell))), r = Math.min(rows - 1, Math.max(0, Math.round((oz + H / 2) / cell)))
          const gy = g[r * cols + c]
          return new THREE.Vector3(ox, (Number.isFinite(gy) ? gy : 0) + 0.4, oz)
        })
        scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineDashedMaterial({ color: '#ffffff', dashSize: 4, gapSize: 3 })).computeLineDistances())
      }
      const zoneGroup = new THREE.Group()
      scene.add(zoneGroup)

      const [cc, rc] = d.geo
      const ll = (lng: number, lat: number): [number, number, number] => {
        const c = cc[0] * lng + cc[1] * lat + cc[2], r = rc[0] * lng + rc[1] * lat + rc[2]
        const i = Math.min(rows - 1, Math.max(0, Math.floor(r))) * cols + Math.min(cols - 1, Math.max(0, Math.floor(c)))
        return [c * cell - W / 2, Number.isFinite(g[i]) ? g[i] : 0, r * cell - H / 2]
      }

      // oblique view from the south, as an aerial photo
      const R = Math.max(W, H), dist = (R / (2 * Math.tan((cam.fov * Math.PI) / 360))) * (close ? 0.74 : 0.95)  // the whole site in view
      cam.position.copy(new THREE.Vector3(0.12, close ? 0.5 : 0.6, 0.8).normalize().multiplyScalar(dist))
      controls.target.set(0, 0, 0)
      const det = cc[0] * rc[1] - cc[1] * rc[0]
      const inv = (sx: number, sz: number): [number, number, number] => {
        const c = (sx + W / 2) / cell, r = (sz + H / 2) / cell
        const lng = (rc[1] * (c - cc[2]) - cc[1] * (r - rc[2])) / det, lat = (cc[0] * (r - rc[2]) - rc[0] * (c - cc[2])) / det
        const i = Math.min(rows - 1, Math.max(0, Math.floor(r))) * cols + Math.min(cols - 1, Math.max(0, Math.floor(c)))
        return [lng, lat, Number.isFinite(g[i]) ? g[i] : 0]
      }
      ctx.current = { data: d, ground, roofs, bars, zones: zoneGroup, ll, inv }
      setCentre(d.centre)
      setMsg('')
      setReady(true)
    }, (e) => !gone && setMsg((e as Error).message))

    const ray = new THREE.Raycaster(), ndc = new THREE.Vector2()
    const move = (ev: PointerEvent) => {
      const k = ctx.current
      if (!k || ev.buttons) return setProbe(null)
      const b = renderer.domElement.getBoundingClientRect()
      ndc.set(((ev.clientX - b.left) / b.width) * 2 - 1, -((ev.clientY - b.top) / b.height) * 2 + 1)
      ray.setFromCamera(ndc, cam)
      const hit = ray.intersectObject(k.ground)[0]
      if (!hit) return setProbe(null)
      const { cols, rows, cell } = k.data
      const c = Math.floor((hit.point.x + (cols * cell) / 2) / cell), r = Math.floor((hit.point.z + (rows * cell) / 2) / cell)
      const i = Math.min(rows - 1, Math.max(0, r)) * cols + Math.min(cols - 1, Math.max(0, c))
      const s = grid.current.surface?.[i], f = grid.current.field?.[i]
      setProbe({ x: ev.clientX - b.left, y: ev.clientY - b.top, s: Number.isFinite(s) ? s : undefined, f: Number.isFinite(f) ? f : undefined })
    }
    const leave = () => setProbe(null)
    renderer.domElement.addEventListener('pointermove', move)
    renderer.domElement.addEventListener('pointerleave', leave)

    let lastLen = 0
    renderer.setAnimationLoop(() => {
      controls.update()
      renderer.render(scene, cam)
      labels.render(scene, cam)
      if (compass.current) compass.current.style.transform = `rotate(${controls.getAzimuthalAngle()}rad)`
      if (scale.current) {  // metres per pixel at the view's centre
        const mpp = (2 * cam.position.distanceTo(controls.target) * Math.tan((cam.fov * Math.PI) / 360)) / Math.max(host.clientHeight, 1)
        const len = niceLength(mpp)
        scale.current.style.width = `${len / mpp}px`
        if (len !== lastLen) { scale.current.dataset.len = `${len} m`; lastLen = len }
      }
    })
    return () => {
      gone = true
      ctx.current = null
      setReady(false)
      renderer.setAnimationLoop(null)
      renderer.domElement.removeEventListener('pointermove', move)
      renderer.domElement.removeEventListener('pointerleave', leave)
      ro.disconnect()
      controls.dispose()
      renderer.domElement.removeEventListener('wheel', onWheel, { capture: true })
      clearTimeout(hintT)
      scene.traverse((o) => { if (o instanceof THREE.Mesh || o instanceof THREE.Line) { o.geometry.dispose(); (o.material as THREE.Material).dispose() } })
      renderer.dispose()
      host.replaceChildren()
    }
  }, [id])

  // the moment's values: ground and roofs in surface temperature, bars in the field's classes
  useEffect(() => {
    if (!ready || (!hour && !live)) return
    let gone = false
    api.sceneValues(id, field, hour, live).then((v) => {
      const k = ctx.current
      if (gone || !k) return
      const surface = v.surface ? floats(v.surface) : undefined
      grid.current = { surface: field === 'shade' ? undefined : surface, field: v.field ? floats(v.field) : undefined }
      const [lo, hi] = v.surfaceRange ?? [0, 1]
      const attr = k.ground.geometry.getAttribute('color') as THREE.BufferAttribute
      const c = new THREE.Color()
      const fv = drape && field !== 'shade' ? grid.current.field : undefined
      for (let i = 0; i < attr.count; i++) {
        const s = surface?.[i] ?? NaN, f = fv?.[i] ?? NaN
        if (fv && Number.isFinite(f)) rampColor(field, f, c)
        else if (!Number.isFinite(s)) c.copy(NONE)
        else if (field === 'shade') c.copy(s > 0.5 ? SUN : SHADE)
        else surfColor((s - lo) / Math.max(hi - lo, 0.1), c)
        attr.setXYZ(i, c.r, c.g, c.b)
      }
      attr.needsUpdate = true
      k.roofs.forEach((m, i) => {
        const r = v.roofs?.[i]
        ;(m.material as THREE.MeshLambertMaterial).color.copy(ROOF_LOW).lerp(ROOF_HIGH, r == null ? 0 : Math.min(1, Math.max(0, (r - lo) / Math.max(hi - lo, 0.1))))
      })
      const cls = classes(field, v.breaks)
      const mtx = new THREE.Matrix4()
      k.data.bars.forEach((_, i) => {
        const b = v.bars?.[i]
        k.bars.getMatrixAt(i, mtx)
        const s = new THREE.Vector3(); mtx.decompose(new THREE.Vector3(), new THREE.Quaternion(), s)
        const show = field !== 'shade' && b != null && !drape
        if (show) k.bars.setColorAt(i, c.set(cls.of(b)))
        if (show !== s.y > 0.01) {  // hide bars with no value (and in the shade view)
          const p = new THREE.Vector3().setFromMatrixPosition(mtx)
          const bh = Math.max(4, k.data.barStep * 0.9), bw = Math.max(0.5, k.data.barStep * 0.14)
          k.bars.setMatrixAt(i, mtx.makeScale(bw, show ? bh : 0.001, bw).setPosition(p))
        }
      })
      k.bars.instanceMatrix.needsUpdate = true
      if (k.bars.instanceColor) k.bars.instanceColor.needsUpdate = true
      setVals(v)
      setMsg('')
    }, (e) => !gone && setMsg((e as Error).message))
    return () => { gone = true }
  }, [ready, id, field, hour, live, drape])

  // risk zones: outlined on the ground in their category colour, with their name
  useEffect(() => {
    const k = ctx.current
    if (!ready || !k) return
    const added: THREE.Object3D[] = []
    for (const zn of zones) {
      const pts = zn.ring.map(([lng, lat]) => { const [px, py, pz] = k.ll(lng, lat); return new THREE.Vector3(px, py + 0.6, pz) })
      const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: CAT_COLOR[zn.category] }))
      const [cx, cy, cz] = k.ll(zn.centroid.lng, zn.centroid.lat)
      const tag = document.createElement('span')
      tag.className = 'h3d-tag'
      tag.textContent = `${engineText(zn.label)} · ${CAT_LABEL[zn.category]}`
      tag.style.background = CAT_COLOR[zn.category]
      tag.style.color = CAT_INK[zn.category]
      const label = new CSS2DObject(tag)
      label.position.set(cx, cy + Math.max(8, k.data.barStep * 1.6), cz)
      k.zones.add(line, label)
      added.push(line, label)
    }
    return () => {
      for (const o of added) {
        if (o instanceof CSS2DObject) o.element.remove()
        if (o instanceof THREE.Line) { o.geometry.dispose(); (o.material as THREE.Material).dispose() }
        k.zones.remove(o)
      }
    }
  }, [ready, zones])

  // cameras: view pyramids (north = -z, east = +x in the scene)
  useEffect(() => {
    const k = ctx.current
    if (!ready || !k || !cameras.length) return
    const added: THREE.Object3D[] = []
    for (const c of cameras) {
      const [px, py, pz] = k.ll(c.lon, c.lat)
      const apex = new THREE.Vector3(px, py + c.heightM, pz)
      const p = (c.pan * Math.PI) / 180, t = (c.tilt * Math.PI) / 180
      const fwd = new THREE.Vector3(Math.sin(p) * Math.cos(t), -Math.sin(t), -Math.cos(p) * Math.cos(t))
      const right = new THREE.Vector3(Math.cos(p), 0, Math.sin(p))
      const up = new THREE.Vector3().crossVectors(right, fwd)
      let pts: THREE.Vector3[]
      if (c.hfov >= 150) {  // panoramic: a fan of directions over the horizontal angle, top and bottom edges
        const dir = (a: number, e: number) => fwd.clone().multiplyScalar(Math.cos(a) * Math.cos(e)).add(right.clone().multiplyScalar(Math.sin(a) * Math.cos(e))).add(up.clone().multiplyScalar(Math.sin(e)))
        const h = (c.hfov * Math.PI) / 360, v = (c.vfov * Math.PI) / 360, n = 12
        pts = []
        for (const e of [v, -v]) for (let i = 0; i < n; i++) {
          const a0 = -h + (2 * h * i) / n, a1 = -h + (2 * h * (i + 1)) / n
          pts.push(apex.clone().add(dir(a0, e).multiplyScalar(c.range)), apex.clone().add(dir(a1, e).multiplyScalar(c.range)))
        }
        for (const a of [-h, 0, h]) for (const e of [v, -v]) pts.push(apex, apex.clone().add(dir(a, e).multiplyScalar(c.range)))
      } else {
        const th = Math.tan((c.hfov * Math.PI) / 360), tv = Math.tan((c.vfov * Math.PI) / 360)
        const corner = (sx: number, sy: number) => apex.clone().add(fwd.clone().add(right.clone().multiplyScalar(sx * th)).add(up.clone().multiplyScalar(sy * tv)).multiplyScalar(c.range))
        const cs = [corner(-1, 1), corner(1, 1), corner(1, -1), corner(-1, -1)]
        pts = [apex, cs[0], apex, cs[1], apex, cs[2], apex, cs[3], cs[0], cs[1], cs[1], cs[2], cs[2], cs[3], cs[3], cs[0]]
      }
      const lines = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts),
        c.dashed ? new THREE.LineDashedMaterial({ color: c.color, dashSize: 1.5, gapSize: 1, transparent: true, opacity: 0.8 })
          : new THREE.LineBasicMaterial({ color: c.color, transparent: true, opacity: c.selected ? 1 : 0.75 }))
      if (c.dashed) lines.computeLineDistances()
      const tag = document.createElement('span')
      tag.className = 'h3d-tag'
      tag.textContent = c.id
      tag.style.background = c.color
      tag.style.color = '#0b1220'
      const label = new CSS2DObject(tag)
      label.position.copy(apex).add(new THREE.Vector3(0, 3, 0))
      k.zones.add(lines, label)
      added.push(lines, label)
    }
    return () => {
      for (const o of added) {
        if (o instanceof CSS2DObject) o.element.remove()
        if (o instanceof THREE.LineSegments) { o.geometry.dispose(); (o.material as THREE.Material).dispose() }
        k.zones.remove(o)
      }
    }
  }, [ready, cameras])

  useEffect(() => { const k = ctx.current; if (ready && k) k.bars.visible = showBars }, [ready, showBars])

  // a click on the model -> position and height above the ground (Add existing camera / mounting spot)
  const pickRef = useRef(onPick)
  pickRef.current = onPick
  useEffect(() => {
    const k = ctx.current, host = el.current
    const canvas = host?.querySelector('canvas')
    if (!ready || !k || !onPick || !canvas) return
    const ray = new THREE.Raycaster(), ndc = new THREE.Vector2()
    let down: [number, number] | null = null
    const pd = (e: PointerEvent) => { down = [e.clientX, e.clientY] }
    const pu = (e: PointerEvent) => {
      if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4) return  // a drag turns the view
      const b = canvas.getBoundingClientRect()
      ndc.set(((e.clientX - b.left) / b.width) * 2 - 1, -((e.clientY - b.top) / b.height) * 2 + 1)
      const cam3 = camRef.current
      if (!cam3) return
      ray.setFromCamera(ndc, cam3)
      const hit = ray.intersectObjects([k.ground, ...k.roofs], false)[0]
      if (!hit) return
      const [lng, lat, gy] = k.inv(hit.point.x, hit.point.z)
      pickRef.current?.({ lat: +lat.toFixed(7), lon: +lng.toFixed(7), heightM: Math.max(0, +(hit.point.y - gy).toFixed(1)) })
    }
    canvas.addEventListener('pointerdown', pd)
    canvas.addEventListener('pointerup', pu)
    canvas.style.cursor = 'crosshair'
    return () => { canvas.removeEventListener('pointerdown', pd); canvas.removeEventListener('pointerup', pu); canvas.style.cursor = '' }
  }, [ready, onPick])

  // a 2D layer (Web Mercator image) draped on the ground: covered / uncovered / blind spots on the twin
  useEffect(() => {
    const k = ctx.current
    if (!ready || !k || !overlay) return
    let gone = false
    const img = new Image()
    img.crossOrigin = 'use-credentials'
    img.onload = () => {
      if (gone) return
      const cv = document.createElement('canvas')
      cv.width = img.width; cv.height = img.height
      const c2 = cv.getContext('2d', { willReadFrequently: true })
      if (!c2) return
      c2.drawImage(img, 0, 0)
      const px = c2.getImageData(0, 0, cv.width, cv.height).data
      const [[s0, w0], [n0, e0]] = overlay.bounds
      const merc = (lat: number) => Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360))
      const ys = merc(s0), yn = merc(n0)
      const attr = k.ground.geometry.getAttribute('color') as THREE.BufferAttribute
      const pos = k.ground.geometry.getAttribute('position') as THREE.BufferAttribute
      for (let i = 0; i < attr.count; i++) {
        const [lng, lat] = k.inv(pos.getX(i), pos.getZ(i))
        const u = Math.floor(((lng - w0) / (e0 - w0)) * cv.width), v = Math.floor(((yn - merc(lat)) / (yn - ys)) * cv.height)
        let r = 0.85, g = 0.85, b = 0.85
        if (u >= 0 && v >= 0 && u < cv.width && v < cv.height) {
          const j = (v * cv.width + u) * 4, a = px[j + 3] / 255
          r = r * (1 - a) + (px[j] / 255) * a; g = g * (1 - a) + (px[j + 1] / 255) * a; b = b * (1 - a) + (px[j + 2] / 255) * a
        }
        attr.setXYZ(i, r, g, b)
      }
      attr.needsUpdate = true
    }
    img.src = overlay.url
    return () => {
      gone = true
      const attr = k.ground.geometry.getAttribute('color') as THREE.BufferAttribute
      for (let i = 0; i < attr.count; i++) attr.setXYZ(i, 0.85, 0.85, 0.85)
      attr.needsUpdate = true
    }
  }, [ready, overlay])

  // cool areas: outlined in blue on the ground (where people can recover)
  useEffect(() => {
    const k = ctx.current
    if (!ready || !k) return
    const lines = cool.map((c) => new THREE.Line(new THREE.BufferGeometry().setFromPoints(c.ring.map(([lng, lat]) => { const [px, py, pz] = k.ll(lng, lat); return new THREE.Vector3(px, py + 0.5, pz) })),
      new THREE.LineBasicMaterial({ color: COOL })))
    if (lines.length) k.zones.add(...lines)
    return () => { for (const l of lines) { k.zones.remove(l); l.geometry.dispose(); (l.material as THREE.Material).dispose() } }
  }, [ready, cool])

  const leg = LEGENDS[field]
  const cls = classes(field, vals?.breaks)
  return (
    <div className="heat3d">
      <div ref={el} className="three" />
      {!bare && <div className="h3d-title">
        <b>{title}</b>
        {centre && <span className="muted" dir="ltr">({centre[0]}, {centre[1]})</span>}
        <span className="h3d-time" dir="ltr">{live ? `${t('Live')} ${live.slice(11, 16)}` : hour}</span>
      </div>}
      {!bare && <aside className="h3d-legend" dir="ltr">
        {field === 'shade' ? (
          <><b>{t('Shade')}</b><span><i style={{ background: '#f6e7c4' }} />{t('Sun')}</span><span><i style={{ background: '#3c4352' }} />{t('Shade')}</span></>
        ) : (
          <>
            <b>{t(leg.label)} ({leg.unit})</b>
            {[...cls.rows].reverse().map((r) => <span key={r.color + r.text}><i className="bar" style={{ background: r.color }} />{r.text}{r.name && <small> {r.name}</small>}</span>)}
            {vals?.surfaceRange && (
              <>
                <b className="gap">{t('Surface temperature')} (°C)</b>
                <span className="grad"><i style={{ background: 'linear-gradient(#d7301f, #ef6a2a, #f9a03a, #ffd24d, #fff1a8)' }} />
                  <span className="ends"><span>{t('High')}: {fmt(vals.surfaceRange[1])}</span><span>{t('Low')}: {fmt(vals.surfaceRange[0])}</span></span></span>
              </>
            )}
          </>
        )}
        {cool.length > 0 && <span className="gap"><i className="outline" style={{ borderColor: COOL }} />{t('Cool area')}</span>}
      </aside>}
      <div className="h3d-scale"><div ref={scale} /></div>
      <div className="h3d-compass" aria-label={t('North')}><div ref={compass}><i />N</div></div>
      {probe && (probe.s != null || probe.f != null) && (
        <span className="h3d-probe" style={{ left: probe.x + 14, top: probe.y + 14 }} dir="ltr">
          {probe.f != null && <b>{t(leg.label)} {fmt(probe.f)} {leg.unit}</b>}
          {probe.s != null && <span>{t('Surface temperature')} {fmt(probe.s)} °C</span>}
        </span>
      )}
      {msg && <p className="caption h3d-msg">{msg}</p>}
      {zoomHint && <span className="sg-fade pointer-events-none absolute inset-x-0 top-1/2 mx-auto w-max -translate-y-1/2 rounded-lg bg-[rgba(8,20,43,.85)] px-3 py-1.5 text-body font-semibold text-white">
        {t(/Mac|iPhone|iPad/.test(navigator.platform) ? 'Use ⌘ + scroll to zoom the model' : 'Use Ctrl + scroll to zoom the model')}</span>}
    </div>
  )
}
