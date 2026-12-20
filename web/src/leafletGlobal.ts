// leaflet-geoman (boundary drawing) expects Leaflet as the global `L`; import this before it.
import L from 'leaflet'
;(window as unknown as { L: typeof L }).L = L
export default L
