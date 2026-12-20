import { useEffect, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { DRACOLoader } from 'three/examples/jsm/loaders/DRACOLoader.js'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'
import { api } from './api'
import { tx } from './lang'

/** WebODM's textured 3D model of the site (textured_model.glb). Drag to rotate, scroll to zoom, right-drag to pan. */
export function Model3D({ id, kind = 'textured' }: { id: string; kind?: 'textured' | 'pointcloud' }) {
  const el = useRef<HTMLDivElement>(null)
  const [msg, setMsg] = useState(tx('Loading the 3D model from WebODM…'))
  useEffect(() => {
    const host = el.current!
    const renderer = new THREE.WebGLRenderer({ antialias: true })
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    host.appendChild(renderer.domElement)
    const scene = new THREE.Scene()
    scene.background = new THREE.Color(0x9ec5e8)
    scene.add(new THREE.HemisphereLight(0xffffff, 0x777766, 2.2))
    const cam = new THREE.PerspectiveCamera(45, 1, 0.5, 20000)
    const controls = new OrbitControls(cam, renderer.domElement)
    controls.enableDamping = true
    const resize = () => {
      renderer.setSize(host.clientWidth, host.clientHeight)
      cam.aspect = host.clientWidth / Math.max(host.clientHeight, 1)
      cam.updateProjectionMatrix()
    }
    const ro = new ResizeObserver(resize)
    ro.observe(host)
    resize()
    const draco = new DRACOLoader().setDecoderPath('/draco/')  // WebODM compresses its GLB with Draco
    // with the sign-in cookie: on a computer the dashboard (5173) and engine (8000) are different addresses
    let gone = false
    const fit = (obj: THREE.Object3D) => {
      obj.updateMatrixWorld(true)
      const box = new THREE.Box3().setFromObject(obj)
      const c = box.getCenter(new THREE.Vector3()), s = box.getSize(new THREE.Vector3())
      obj.position.sub(c)
      scene.add(obj)
      const r = Math.max(s.x, s.y, s.z)
      cam.position.set(0, r * 0.6, r * 0.8)
      controls.target.set(0, 0, 0)
      return s
    }
    if (kind === 'pointcloud') {   // WebODM's point cloud (engine: at most 1.5 million points, coloured)
      setMsg(tx('Loading the point cloud…'))
      fetch(api.pointcloudUrl(id), { credentials: 'include' }).then(async (r) => {
        if (!r.ok) throw new Error(await r.text())
        const buf = await r.arrayBuffer()
        if (gone) return
        const n = new Uint32Array(buf, 0, 1)[0]
        const pos = new Float32Array(buf, 4, n * 3), col = new Uint8Array(buf, 4 + n * 12, n * 3)
        const geo = new THREE.BufferGeometry()
        geo.setAttribute('position', new THREE.BufferAttribute(pos, 3))
        const lut = new Float32Array(256).map((_, i) => { const c = i / 255; return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4 })   // photo colours are sRGB
        const lin = new Float32Array(col.length)
        for (let i = 0; i < col.length; i++) lin[i] = lut[col[i]]
        geo.setAttribute('color', new THREE.BufferAttribute(lin, 3))
        const pts = new THREE.Points(geo, new THREE.PointsMaterial({ size: 0.4, vertexColors: true, sizeAttenuation: true }))
        pts.rotation.x = -Math.PI / 2   // z up -> three.js y up
        const s = fit(pts)
        setMsg(tx('Point cloud from the drone photos (WebODM): {n} points, about {m} m across.', { n: n.toLocaleString(), m: Math.round(Math.max(s.x, s.z)) }))
      }).catch((e) => { console.error('point cloud', e); if (!gone) setMsg(tx('No point cloud for this site.')) })
    } else new GLTFLoader().setDRACOLoader(draco).setWithCredentials(true).load(api.glbUrl(id), (g) => {
      g.scene.rotation.x = -Math.PI / 2  // WebODM's model is z-up (east, north, up); three.js is y-up
      const s = fit(g.scene)
      setMsg(tx('3D model from the drone photos (WebODM), about {m} m across.', { m: Math.round(Math.max(s.x, s.z)) }))
    }, undefined, (e) => (console.error('3D model', e), setMsg(tx('No 3D model for this analysis (WebODM textured model not available).'))))
    renderer.setAnimationLoop(() => (controls.update(), renderer.render(scene, cam)))
    return () => {
      gone = true
      renderer.setAnimationLoop(null)
      ro.disconnect()
      controls.dispose()
      draco.dispose()
      renderer.dispose()
      host.removeChild(renderer.domElement)
    }
  }, [id, kind])
  return (
    <div className="model3d">
      <div ref={el} className="three" />
      <p className="caption">{msg}</p>
    </div>
  )
}
