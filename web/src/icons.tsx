/** Small line icons (currentColor), so sections and values read at a glance. */
type P = { size?: number; className?: string; title?: string }
const Svg = ({ size = 18, className, title, children }: P & { children: React.ReactNode }) => (
  <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.8} strokeLinecap="round" strokeLinejoin="round"
    className={`icon ${className ?? ''}`} role={title ? 'img' : undefined} aria-hidden={title ? undefined : true}>{title && <title>{title}</title>}{children}</svg>
)

/** A site weather station: mast, wind cups and vane, sensor screen and solar panel. */
export const StationIcon = (p: P) => (
  <Svg {...p}>
    <path d="M12 22V6" />
    <path d="M12 6h5M17 6l2-2.5M17 6l2 2.5" />
    <circle cx="20.2" cy="3.3" r="1" /><circle cx="20.2" cy="8.7" r="1" />
    <path d="M12 9H7.5M6 6.5h3v6H6z" />
    <path d="M12 15l5 1.5-1.5 4-5-1.5z" />
  </Svg>
)
export const ThermoIcon = (p: P) => <Svg {...p}><path d="M10 14.5V5a2 2 0 1 1 4 0v9.5a4 4 0 1 1-4 0z" /><path d="M12 9v7" /></Svg>
export const DropIcon = (p: P) => <Svg {...p}><path d="M12 3s6 6.5 6 11a6 6 0 0 1-12 0c0-4.5 6-11 6-11z" /></Svg>
export const SunIcon = (p: P) => <Svg {...p}><circle cx="12" cy="12" r="4" /><path d="M12 2v2M12 20v2M2 12h2M20 12h2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" /></Svg>
export const WindIcon = (p: P) => <Svg {...p}><path d="M3 8h11a3 3 0 1 0-3-3M3 12h16a3 3 0 1 1-3 3M3 16h8" /></Svg>
export const ClockIcon = (p: P) => <Svg {...p}><circle cx="12" cy="12" r="9" /><path d="M12 7v5l3 2" /></Svg>
export const LinkIcon = (p: P) => <Svg {...p}><path d="M10 14a4 4 0 0 0 5.7 0l3-3a4 4 0 0 0-5.7-5.7l-1 1" /><path d="M14 10a4 4 0 0 0-5.7 0l-3 3a4 4 0 0 0 5.7 5.7l1-1" /></Svg>
export const BellIcon = (p: P) => <Svg {...p}><path d="M6 16V11a6 6 0 0 1 12 0v5l1.5 2h-15z" /><path d="M10 20a2 2 0 0 0 4 0" /></Svg>
export const UsersIcon = (p: P) => <Svg {...p}><circle cx="9" cy="8" r="3.5" /><path d="M2.5 20a6.5 6.5 0 0 1 13 0" /><circle cx="17" cy="9" r="2.5" /><path d="M16 14.5a5 5 0 0 1 5.5 5" /></Svg>
export const GaugeIcon = (p: P) => <Svg {...p}><path d="M4 18a8 8 0 1 1 16 0" /><path d="M12 18l4-6" /></Svg>
export const BatteryIcon = (p: P) => <Svg {...p}><rect x="3" y="7" width="16" height="10" rx="2" /><path d="M22 11v2M6 10v4" /></Svg>
export const ToolIcon = (p: P) => <Svg {...p}><path d="M14.5 6.5a4 4 0 0 0 5 5L12 19l-3.5.5L9 16z" /><path d="M14.5 6.5l3-3" /></Svg>
export const AreaIcon = (p: P) => <Svg {...p}><path d="M4 7l5-3 6 3 5-3v13l-5 3-6-3-5 3z" /><path d="M9 4v13M15 7v13" /></Svg>
export const PlusIcon = (p: P) => <Svg {...p}><path d="M12 5v14M5 12h14" /></Svg>
export const CloseIcon = (p: P) => <Svg {...p}><path d="M6 6l12 12M18 6L6 18" /></Svg>
export const LogIcon = (p: P) => <Svg {...p}><rect x="5" y="3" width="14" height="18" rx="2" /><path d="M9 8h6M9 12h6M9 16h4" /></Svg>
export const InfoIcon = (p: P) => <Svg {...p}><circle cx="12" cy="12" r="9" /><path d="M12 11v6M12 7.5v.5" /></Svg>
// menu
export const HomeIcon = (p: P) => <Svg {...p}><path d="M3 11l9-7 9 7" /><path d="M5 10v10h5v-6h4v6h5V10" /></Svg>
export const DroneIcon = (p: P) => <Svg {...p}><rect x="9" y="10" width="6" height="4" rx="1" /><path d="M9 11L5.5 7.5M15 11l3.5-3.5M9 13l-3.5 3.5M15 13l3.5 3.5" /><circle cx="5" cy="7" r="2.2" /><circle cx="19" cy="7" r="2.2" /><circle cx="5" cy="17" r="2.2" /><circle cx="19" cy="17" r="2.2" /></Svg>
export const CubeIcon = (p: P) => <Svg {...p}><path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z" /><path d="M4 7.5l8 4.5 8-4.5M12 12v9" /></Svg>
export const CameraIcon = (p: P) => <Svg {...p}><rect x="2.5" y="7" width="13" height="10" rx="2" /><path d="M15.5 10.5l6-3v9l-6-3" /></Svg>
export const BarsIcon = (p: P) => <Svg {...p}><path d="M5 20V12M10 20V6M15 20v-9M20 20V9M3 20h18" /></Svg>
export const ShieldIcon = (p: P) => <Svg {...p}><path d="M12 3l7 3v5c0 4.5-3 8-7 10-4-2-7-5.5-7-10V6z" /><path d="M9 12l2 2 4-4" /></Svg>
export const HeartIcon = (p: P) => <Svg {...p}><path d="M12 20s-7-4.4-7-10a4 4 0 0 1 7-2.6A4 4 0 0 1 19 10c0 5.6-7 10-7 10z" /></Svg>
export const PulseIcon = (p: P) => <Svg {...p}><path d="M3 12h4l2-5 4 10 2-5h6" /></Svg>
export const PersonIcon = (p: P) => <Svg {...p}><circle cx="12" cy="7" r="3.5" /><path d="M5 21a7 7 0 0 1 14 0" /></Svg>
export const EngineIcon = (p: P) => <Svg {...p}><circle cx="12" cy="12" r="3" /><path d="M12 2v3M12 19v3M2 12h3M19 12h3M4.9 4.9l2.1 2.1M17 17l2.1 2.1M4.9 19.1L7 17M17 7l2.1-2.1" /></Svg>
export const ChartIcon = (p: P) => <Svg {...p}><path d="M3 20h18" /><path d="M4 16l5-6 4 3 7-8" /></Svg>
export const GearIcon = (p: P) => <Svg {...p}><circle cx="12" cy="12" r="3" /><path d="M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.8-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z" /></Svg>
export const FlowIcon = (p: P) => <Svg {...p}><rect x="3" y="4" width="6" height="6" rx="1" /><rect x="15" y="14" width="6" height="6" rx="1" /><path d="M9 7h4a2 2 0 0 1 2 2v5" /></Svg>
export const SendIcon = (p: P) => <Svg {...p}><path d="M4 12l16-8-6 16-2-7z" /></Svg>

/** Weather values with their icons: 🌡 °C · 💧 % · ☀ W/m² · 💨 m/s (only what is known). */
export function WeatherLine({ w }: { w: { ta?: number | null; rh?: number | null; ghi?: number | null; ws?: number | null } }) {
  return (
    <span className="wx-line" dir="ltr">
      {w.ta != null && <span><ThermoIcon size={14} />{w.ta} °C</span>}
      {w.rh != null && <span><DropIcon size={14} />{w.rh} %</span>}
      {w.ghi != null && <span><SunIcon size={14} />{w.ghi} W/m²</span>}
      {w.ws != null && <span><WindIcon size={14} />{w.ws} m/s</span>}
    </span>
  )
}
