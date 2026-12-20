import { CircleAlert, CircleCheck, CircleX, Copy } from 'lucide-react'
import type { DjiDevice, DjiStatus } from './api'
import { useT } from './lang'
import { GREEN, Info, ORANGE, Pill, RED, Skeleton } from './kit'

const SETUP: Record<string, string> = {
  app_id: 'DJI App ID', app_key: 'DJI App Key', app_license: 'DJI App License', public_url: 'engine address', mqtt: 'message server', storage: 'photo store',
}

/** DJI drones flown with DJI Pilot 2: what is set up, the address to type in Pilot 2, and the drones online now.
 * Missions reach Pilot 2's route library and photos come back by themselves; flying stays in the pilot's hands. */
export function DjiPanel({ st }: { st: DjiStatus | null }) {
  const { t } = useT()
  if (!st) return <div className="grid gap-1.5"><Skeleton h={18} /><Skeleton h={18} /><Skeleton h={18} /></div>
  const s = st.setup
  const djiMissing = s.missing.filter((m) => m.startsWith('app_'))
  const items: { ok: 'pass' | 'warn' | 'block'; text: string }[] = [
    { ok: djiMissing.length ? 'block' : 'pass', text: djiMissing.length ? t('Missing from developer.dji.com: {x}. Type them into engine/data/djicloud.json.', { x: djiMissing.map((m) => SETUP[m]).join(', ') }) : t('DJI Cloud API app: set (App ID {id}).', { id: s.appId ?? '' }) },
    { ok: s.mqtt && s.storage ? 'pass' : 'block', text: s.mqtt && s.storage ? t('Message server and photo store set up.') : t('Not set up yet: run "make djicloud" in the project folder.') },
    { ok: st.messageServer.connected ? 'pass' : 'block', text: st.messageServer.connected ? t('The engine is connected to the message server.') : t('The engine is not connected to the message server: start it with "make djicloud", then restart the engine.') },
  ]
  const drones = st.devices.filter((d) => d.kind === 'drone')
  const rcs = st.devices.filter((d) => d.kind === 'gateway')
  return (
    <div className="grid gap-2">
      <ul className="m-0 grid list-none gap-1 p-0">
        {items.map((i, k) => (
          <li key={k} className="flex gap-2">
            {i.ok === 'pass' ? <CircleCheck size={15} className="mt-0.5 flex-none" style={{ color: GREEN }} /> : i.ok === 'warn' ? <CircleAlert size={15} className="mt-0.5 flex-none" style={{ color: ORANGE }} /> : <CircleX size={15} className="mt-0.5 flex-none" style={{ color: RED }} />}
            <span>{i.text}</span>
          </li>
        ))}
      </ul>
      {s.pilotUrl && (
        <div className="grid gap-1 rounded-md bg-card2 p-2">
          <span className="text-mute">{t('In DJI Pilot 2: Cloud Service → Open Platform, enter this address, then sign in with your SOLGUARD account:')}</span>
          <span className="flex items-center gap-2"><b dir="ltr" className="select-all">{s.pilotUrl}</b>
            <button className="small" onClick={() => navigator.clipboard?.writeText(s.pilotUrl!)} aria-label={t('Copy')}><Copy size={12} /></button></span>
          <small className="text-mute">{t('The controller must be on the same network as this computer.')}</small>
        </div>
      )}
      {rcs.length === 0 ? <p className="m-0 text-mute">{t('No DJI controller connected yet.')}</p> : (
        <ul className="m-0 grid list-none gap-1.5 p-0">
          {rcs.map((rc) => {
            const dr = drones.find((d) => d.gateway === rc.sn)
            return (
              <li key={rc.sn} className="grid gap-1 rounded-md bg-card2 p-2">
                <div className="flex flex-wrap items-center gap-2">
                  <Pill c={rc.online ? GREEN : RED}>{rc.online ? t('Connected') : t('Offline')}</Pill>
                  <b>{dr?.model ?? rc.model ?? t('DJI drone')}</b><span className="text-mute" dir="ltr">{dr?.sn ?? rc.sn}</span>
                </div>
                {dr && dr.online && <Tele d={dr} />}
                {(!dr || !dr.online) && <small className="text-mute">{t('Controller connected; the drone is off or not linked.')}</small>}
              </li>
            )
          })}
        </ul>
      )}
      <span className="flex items-center gap-1 text-mute">{t('Missions and photos sync by themselves.')}<Info>{t('Approved missions for this drone appear in Pilot 2 → Flight Route (cloud library). Photos come back to Photo quality by themselves. The pilot starts and stops the flight in Pilot 2: DJI allows that from the web only for drones in a DJI Dock.')}</Info></span>
    </div>
  )
}

function Tele({ d }: { d: DjiDevice }) {
  const { t } = useT()
  const v = d.telemetry
  return (
    <div className="flex flex-wrap gap-x-4 gap-y-0.5 text-meta" dir="auto">
      <span>{t('Mode')}: <b>{v.mode ?? '–'}</b></span>
      <span>{t('Battery')}: <b style={v.battery != null && v.battery < 25 ? { color: RED } : undefined}>{v.battery != null ? `${v.battery} %` : '–'}</b></span>
      <span>{t('Height')}: <b>{v.elevation != null ? `${v.elevation.toFixed(1)} m` : '–'}</b></span>
      <span>{t('GPS')}: <b>{v.satellites != null ? t('{n} satellites', { n: v.satellites }) : '–'}{v.rtk ? ' · RTK' : ''}</b></span>
    </div>
  )
}
