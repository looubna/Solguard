import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// public/ holds static files served at the web root (Draco decoder for WebODM's compressed 3D model)
// the 3D views load three.js only when opened: pre-bundle its parts up front so the first open never hits a stale bundle
export default defineConfig({
  plugins: [react()], publicDir: 'public',
  optimizeDeps: { include: ['three', 'three/examples/jsm/controls/OrbitControls.js', 'three/examples/jsm/loaders/DRACOLoader.js',
    'three/examples/jsm/loaders/GLTFLoader.js', 'three/examples/jsm/renderers/CSS2DRenderer.js'] },
})
