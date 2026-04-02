import { useState, useEffect, useCallback, useRef } from 'react'
import { AreaChart, Area, XAxis, YAxis, Tooltip, ResponsiveContainer } from 'recharts'

// ── API polling interval (ms) ─────────────────────────────────────────────────
const POLL_MS = 2000

// ── small helpers ─────────────────────────────────────────────────────────────
const fmt = (iso) => {
  if (!iso) return '—'
  const d = new Date(iso + (iso.endsWith('Z') ? '' : 'Z'))
  return d.toLocaleTimeString('en-IN', { hour12: false })
}

const fmtDwell = (secs) => {
  if (!secs) return '—'
  const m = Math.floor(secs / 60), s = secs % 60
  return m > 0 ? `${m}m ${s}s` : `${s}s`
}

// ── stat card ─────────────────────────────────────────────────────────────────
function StatCard({ label, value, color = '--text', sub }) {
  return (
    <div style={{
      background: 'var(--bg2)', border: '1px solid var(--border)',
      borderRadius: 'var(--radius)', padding: '16px 20px',
    }}>
      <div style={{ fontSize: 11, color: 'var(--muted)', textTransform: 'uppercase', letterSpacing: '.06em', marginBottom: 6 }}>
        {label}
      </div>
      <div style={{ fontSize: 28, fontWeight: 600, color: `var(${color})` }}>{value}</div>
      {sub && <div style={{ fontSize: 11, color: 'var(--muted)', marginTop: 4 }}>{sub}</div>}
    </div>
  )
}

// ── slot pill ─────────────────────────────────────────────────────────────────
function SlotPill({ slot, onClick }) {
  const free = slot.status === 'free'
  const color = free ? 'var(--green)' : 'var(--red)'
  const bg    = free ? 'var(--green-bg)' : 'var(--red-bg)'
  return (
    <div
      onClick={() => onClick(slot)}
      title={slot.plate || (free ? 'Available' : 'Occupied')}
      style={{
        background: bg, border: `1px solid ${color}`, borderRadius: 'var(--radius-sm)',
        padding: '8px 6px', textAlign: 'center', cursor: 'pointer',
        transition: 'transform .12s', userSelect: 'none',
      }}
      onMouseEnter={e => e.currentTarget.style.transform = 'scale(1.06)'}
      onMouseLeave={e => e.currentTarget.style.transform = 'scale(1)'}
    >
      <div style={{ fontSize: 11, fontWeight: 600, color }}>{slot.slot_id}</div>
      <div style={{
        width: 6, height: 6, borderRadius: '50%',
        background: color, margin: '5px auto 4px',
      }} />
      <div style={{
        fontSize: 9, color: 'var(--muted)', fontFamily: 'JetBrains Mono, monospace',
        overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap',
        maxWidth: 56,
      }}>
        {free ? '' : (slot.plate ? slot.plate.slice(-6) : `T${slot.track_id || '?'}`)}
      </div>
    </div>
  )
}

// ── event row ─────────────────────────────────────────────────────────────────
function EventRow({ ev, idx }) {
  const isEntry = ev.event_type === 'entry'
  return (
    <tr style={{ background: idx % 2 === 0 ? 'transparent' : 'rgba(255,255,255,.02)' }}>
      <td style={{ padding: '7px 12px', fontFamily: 'JetBrains Mono, monospace', fontSize: 11, color: 'var(--muted)' }}>
        {fmt(ev.timestamp)}
      </td>
      <td style={{ padding: '7px 8px' }}>
        <span style={{
          fontSize: 10, fontWeight: 600, padding: '2px 8px', borderRadius: 20,
          background: isEntry ? 'var(--green-bg)' : 'var(--red-bg)',
          color: isEntry ? 'var(--green)' : 'var(--red)',
          textTransform: 'uppercase', letterSpacing: '.05em',
        }}>
          {ev.event_type}
        </span>
      </td>
      <td style={{ padding: '7px 8px', fontFamily: 'JetBrains Mono, monospace', fontSize: 11 }}>
        {ev.plate
          ? <span style={{ background: 'var(--bg3)', border: '1px solid var(--border2)', borderRadius: 4, padding: '1px 6px' }}>{ev.plate}</span>
          : <span style={{ color: 'var(--muted)' }}>—</span>
        }
      </td>
      <td style={{ padding: '7px 8px', color: 'var(--muted)', fontSize: 12 }}>{ev.slot_id}</td>
      <td style={{ padding: '7px 8px', color: 'var(--muted)', fontSize: 12 }}>{fmtDwell(ev.dwell_secs)}</td>
      <td style={{ padding: '7px 12px' }}>
        {ev.ocr_conf != null && (
          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <div style={{ width: 40, height: 3, background: 'var(--border)', borderRadius: 2, overflow: 'hidden' }}>
              <div style={{ width: `${Math.round(ev.ocr_conf * 100)}%`, height: '100%', background: 'var(--green)', borderRadius: 2 }} />
            </div>
            <span style={{ fontSize: 10, color: 'var(--muted)' }}>{Math.round(ev.ocr_conf * 100)}%</span>
          </div>
        )}
      </td>
    </tr>
  )
}

// ── slot detail modal ─────────────────────────────────────────────────────────
function SlotModal({ slot, onClose }) {
  if (!slot) return null
  const free = slot.status === 'free'
  return (
    <div
      onClick={onClose}
      style={{
        position: 'fixed', inset: 0, background: 'rgba(0,0,0,.6)',
        display: 'flex', alignItems: 'center', justifyContent: 'center', zIndex: 100,
      }}
    >
      <div
        onClick={e => e.stopPropagation()}
        style={{
          background: 'var(--bg2)', border: '1px solid var(--border2)',
          borderRadius: 14, padding: 28, minWidth: 280,
        }}
      >
        <div style={{ fontSize: 20, fontWeight: 600, marginBottom: 16 }}>Slot {slot.slot_id}</div>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <Row k="Status" v={slot.status.toUpperCase()} color={free ? '--green' : '--red'} />
          <Row k="Plate"  v={slot.plate || 'Not read yet'} mono />
          <Row k="Track ID" v={slot.track_id != null ? `T${slot.track_id}` : '—'} />
        </div>
        <button
          onClick={onClose}
          style={{
            marginTop: 20, width: '100%', padding: '9px 0',
            background: 'var(--bg3)', border: '1px solid var(--border2)',
            borderRadius: 8, color: 'var(--text)', cursor: 'pointer', fontSize: 13,
          }}
        >
          Close
        </button>
      </div>
    </div>
  )
}

function Row({ k, v, color, mono }) {
  return (
    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
      <span style={{ color: 'var(--muted)', fontSize: 12 }}>{k}</span>
      <span style={{
        fontSize: 13, fontWeight: 500,
        color: color ? `var(${color})` : 'var(--text)',
        fontFamily: mono ? 'JetBrains Mono, monospace' : undefined,
      }}>{v}</span>
    </div>
  )
}

// ── main app ──────────────────────────────────────────────────────────────────
export default function App() {
  const [data,        setData]       = useState({ slots: [], stats: {}, events: [] })
  const [selected,    setSelected]   = useState(null)
  const [now,         setNow]        = useState(new Date())
  const [connErr,     setConnErr]    = useState(false)
  const [occupancyHistory, setOccHistory] = useState([])
  const tickRef = useRef(0)

  // clock
  useEffect(() => {
    const t = setInterval(() => setNow(new Date()), 1000)
    return () => clearInterval(t)
  }, [])

  // polling
  const poll = useCallback(async () => {
    try {
      const r = await fetch('/api/snapshot')
      if (!r.ok) throw new Error('bad response')
      const d = await r.json()
      setData(d)
      setConnErr(false)
      tickRef.current++
      // occupancy history (last 30 data points)
      if (tickRef.current % 5 === 0) {
        setOccHistory(prev => {
          const next = [...prev, {
            t: new Date().toLocaleTimeString('en-IN', { hour12: false, minute: '2-digit', second: '2-digit' }),
            occ: d.stats?.occupied ?? 0,
            free: d.stats?.free ?? 0,
          }]
          return next.slice(-30)
        })
      }
    } catch {
      setConnErr(true)
    }
  }, [])

  useEffect(() => {
    poll()
    const t = setInterval(poll, POLL_MS)
    return () => clearInterval(t)
  }, [poll])

  const { stats = {}, slots = [], events = [] } = data
  const total = stats.total || 0
  const occ   = stats.occupied || 0
  const free  = stats.free || 0
  const pct   = total > 0 ? Math.round((occ / total) * 100) : 0

  return (
    <div style={{ minHeight: '100vh', padding: '20px 24px', maxWidth: 1400, margin: '0 auto' }}>
      {/* header */}
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 24 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
          <div style={{
            width: 10, height: 10, borderRadius: '50%',
            background: connErr ? 'var(--red)' : 'var(--green)',
            boxShadow: `0 0 8px ${connErr ? 'var(--red)' : 'var(--green)'}`,
            animation: connErr ? 'none' : 'pulse 1.4s ease-in-out infinite',
          }} />
          <span style={{ fontSize: 18, fontWeight: 600 }}>Smart AI Parking</span>
          {connErr && <span style={{ fontSize: 11, color: 'var(--red)', background: 'var(--red-bg)', padding: '2px 8px', borderRadius: 20 }}>Reconnecting…</span>}
        </div>
        <div style={{ fontFamily: 'JetBrains Mono, monospace', fontSize: 12, color: 'var(--muted)' }}>
          {now.toLocaleDateString('en-IN')}  {now.toLocaleTimeString('en-IN', { hour12: false })}
          {stats.fps != null && <span style={{ marginLeft: 16 }}>{stats.fps} FPS</span>}
        </div>
      </div>

      {/* stat cards */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, minmax(0,1fr))', gap: 14, marginBottom: 20 }}>
        <StatCard label="Total Slots"    value={total} />
        <StatCard label="Available"      value={free}  color="--green" sub={`${100 - pct}% free`} />
        <StatCard label="Occupied"       value={occ}   color="--red"   sub={`${pct}% full`} />
        <StatCard label="Avg. Dwell"     value={stats.avg_dwell_mins != null ? `${stats.avg_dwell_mins}m` : '—'} color="--amber" />
      </div>

      {/* main grid: camera + slot map */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16, marginBottom: 16 }}>
        {/* camera feed */}
        <Panel label="Camera Feed" badge={<LiveBadge />}>
          <div style={{ background: '#000', borderRadius: 8, overflow: 'hidden', aspectRatio: '16/9' }}>
            <img
              src="/video_feed"
              alt="Live camera"
              style={{ width: '100%', height: '100%', objectFit: 'contain', display: 'block' }}
              onError={e => { e.target.style.display = 'none' }}
            />
          </div>
          <div style={{ display: 'flex', gap: 16, marginTop: 10 }}>
            <Legend color="--green" label="Available" />
            <Legend color="--red"   label="Occupied" />
          </div>
        </Panel>

        {/* slot map */}
        <Panel label="Slot Map" badge={<span style={{ fontSize: 11, color: 'var(--muted)' }}>{free} / {total} free</span>}>
          {slots.length === 0
            ? <EmptyState msg="Waiting for slot data…" />
            : (
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(5, 1fr)', gap: 8 }}>
                {slots.map(s => <SlotPill key={s.slot_id} slot={s} onClick={setSelected} />)}
              </div>
            )
          }
          {/* occupancy bar */}
          <div style={{ marginTop: 16 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, color: 'var(--muted)', marginBottom: 6 }}>
              <span>Occupancy</span><span>{pct}%</span>
            </div>
            <div style={{ height: 6, background: 'var(--bg3)', borderRadius: 3, overflow: 'hidden' }}>
              <div style={{
                height: '100%', borderRadius: 3, transition: 'width .5s ease',
                width: `${pct}%`,
                background: pct > 80 ? 'var(--red)' : pct > 50 ? 'var(--amber)' : 'var(--green)',
              }} />
            </div>
          </div>
        </Panel>
      </div>

      {/* occupancy trend */}
      {occupancyHistory.length > 2 && (
        <Panel label="Occupancy Trend" style={{ marginBottom: 16 }}>
          <ResponsiveContainer width="100%" height={120}>
            <AreaChart data={occupancyHistory} margin={{ top: 4, right: 0, bottom: 0, left: -20 }}>
              <defs>
                <linearGradient id="gOcc" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%"  stopColor="#ff5c5c" stopOpacity={0.3} />
                  <stop offset="95%" stopColor="#ff5c5c" stopOpacity={0} />
                </linearGradient>
                <linearGradient id="gFree" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%"  stopColor="#2dd882" stopOpacity={0.3} />
                  <stop offset="95%" stopColor="#2dd882" stopOpacity={0} />
                </linearGradient>
              </defs>
              <XAxis dataKey="t" tick={{ fontSize: 9, fill: '#7b82a0' }} interval="preserveStartEnd" />
              <YAxis tick={{ fontSize: 9, fill: '#7b82a0' }} />
              <Tooltip
                contentStyle={{ background: 'var(--bg2)', border: '1px solid var(--border2)', borderRadius: 8, fontSize: 12 }}
                labelStyle={{ color: 'var(--muted)' }}
              />
              <Area type="monotone" dataKey="occ"  stroke="#ff5c5c" fill="url(#gOcc)"  strokeWidth={1.5} name="Occupied" />
              <Area type="monotone" dataKey="free" stroke="#2dd882" fill="url(#gFree)" strokeWidth={1.5} name="Free" />
            </AreaChart>
          </ResponsiveContainer>
        </Panel>
      )}

      {/* event log */}
      <Panel label="Entry / Exit Log" badge={<span style={{ fontSize: 11, color: 'var(--muted)' }}>latest {events.length}</span>}>
        {events.length === 0
          ? <EmptyState msg="No events yet — waiting for vehicles…" />
          : (
            <div style={{ overflowX: 'auto' }}>
              <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12 }}>
                <thead>
                  <tr>
                    {['Time', 'Event', 'Plate', 'Slot', 'Dwell', 'OCR Conf'].map(h => (
                      <th key={h} style={{
                        textAlign: 'left', padding: '6px 8px', fontSize: 10, fontWeight: 500,
                        color: 'var(--muted)', borderBottom: '1px solid var(--border)',
                        textTransform: 'uppercase', letterSpacing: '.05em',
                      }}>{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {events.map((ev, i) => <EventRow key={i} ev={ev} idx={i} />)}
                </tbody>
              </table>
            </div>
          )
        }
      </Panel>

      <SlotModal slot={selected} onClose={() => setSelected(null)} />

      <style>{`
        @keyframes pulse { 0%,100%{opacity:1;transform:scale(1)} 50%{opacity:.5;transform:scale(1.3)} }
      `}</style>
    </div>
  )
}

// ── tiny sub-components ───────────────────────────────────────────────────────
function Panel({ label, badge, children, style }) {
  return (
    <div style={{
      background: 'var(--bg2)', border: '1px solid var(--border)',
      borderRadius: 'var(--radius)', overflow: 'hidden', ...style,
    }}>
      <div style={{
        padding: '10px 16px', borderBottom: '1px solid var(--border)',
        display: 'flex', alignItems: 'center', justifyContent: 'space-between',
      }}>
        <span style={{ fontSize: 12, fontWeight: 500, color: 'var(--muted)', textTransform: 'uppercase', letterSpacing: '.06em' }}>
          {label}
        </span>
        {badge}
      </div>
      <div style={{ padding: 16 }}>{children}</div>
    </div>
  )
}

function LiveBadge() {
  return (
    <span style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: 11, color: 'var(--green)' }}>
      <span style={{ width: 6, height: 6, borderRadius: '50%', background: 'var(--green)', animation: 'pulse 1.4s ease-in-out infinite' }} />
      Live
    </span>
  )
}

function Legend({ color, label }) {
  return (
    <span style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: 11, color: 'var(--muted)' }}>
      <span style={{ width: 7, height: 7, borderRadius: '50%', background: `var(${color})` }} />
      {label}
    </span>
  )
}

function EmptyState({ msg }) {
  return (
    <div style={{ textAlign: 'center', padding: '32px 0', color: 'var(--muted)', fontSize: 13 }}>
      {msg}
    </div>
  )
}
