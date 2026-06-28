/**
 * VoltGuard BMS v2.1 — AI-Adaptive Battery Management Dashboard
 *
 * Modes
 *   DEMO  — NASA PCoE real discharge data replayed per driving scenario
 *   LIVE  — Real EV battery ECU via OBD2 / CAN bus (hardware required)
 *
 * Driving scenarios (demo mode)
 *   Normal Drive · Aggressive · Highway Cruise · City Stop-Go
 *
 * AI engine stack
 *   EKF (1RC Thevenin) → SoC / OCV / internal resistance estimation
 *   XGBoost (4 models) → stress, temp-60s, degradation rate, RUL
 *   Rule engine        → adaptive interventions guided by ML outputs
 */

import { useState, useEffect, useRef, useCallback, useMemo } from "react";
import {
  AreaChart, Area, LineChart, Line,
  XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, ReferenceLine,
} from "recharts";

// ─── Design tokens ──────────────────────────────────────────────────────────
const C = {
  bg:      "#07090f",
  surface: "#0d1117",
  card:    "#111927",
  cardHi:  "#141d2b",
  border:  "#1c2a3a",
  bordHi:  "#243348",
  text:    "#c8d6ea",
  muted:   "#4d6480",
  dim:     "#2a3850",
  green:   "#22c55e",
  amber:   "#f59e0b",
  red:     "#ef4444",
  blue:    "#3b82f6",
  purple:  "#8b5cf6",
  teal:    "#14b8a6",
  cyan:    "#06b6d4",
};
const MONO = "'JetBrains Mono','Courier New',ui-monospace,monospace";
const SANS = "Inter,'Segoe UI',system-ui,sans-serif";

// ─── Indian EV catalogue ─────────────────────────────────────────────────────
const VEHICLES = [
  { id:"mahindra_be6",      name:"Mahindra BE6",       sub:"59 kWh  ·  NMC  ·  400 V",   type:"car"     },
  { id:"mahindra_be6e",     name:"Mahindra BE6e",      sub:"79 kWh  ·  NMC  ·  400 V",   type:"car"     },
  { id:"tata_nexon_ev_max", name:"Tata Nexon EV Max",  sub:"40.5 kWh  ·  NMC  ·  346 V", type:"car"     },
  { id:"tata_punch_ev",     name:"Tata Punch EV",      sub:"35 kWh  ·  NMC  ·  317 V",   type:"car"     },
  { id:"mg_cyberster",      name:"MG Cyberster",       sub:"77 kWh  ·  NMC  ·  389 V",   type:"car"     },
  { id:"mg_comet_ev",       name:"MG Comet EV",        sub:"17.3 kWh  ·  LFP  ·  243 V", type:"car"     },
  { id:"ola_s1_pro",        name:"Ola S1 Pro Gen-2",   sub:"3.97 kWh  ·  NMC  ·  72 V",  type:"scooter" },
  { id:"ather_450x",        name:"Ather 450X Gen 3",   sub:"2.9 kWh  ·  NMC  ·  60 V",   type:"scooter" },
];

// ─── Driving scenarios ───────────────────────────────────────────────────────
const SCENARIOS = [
  { id:"normal",     label:"Normal Drive",    desc:"Urban / suburban",        color:C.blue,   icon:"◎" },
  { id:"aggressive", label:"Aggressive",      desc:"High-performance",        color:C.red,    icon:"◈" },
  { id:"highway",    label:"Highway Cruise",  desc:"Sustained motorway",      color:C.amber,  icon:"◉" },
  { id:"city",       label:"City Stop-Go",    desc:"Frequent accel/brake",    color:C.teal,   icon:"◌" },
];

// ─── Helpers ─────────────────────────────────────────────────────────────────
const fmt  = (v, d = 1) => (v == null || isNaN(v) ? "—" : Number(v).toFixed(d));
const fmtI = v          => (v == null || isNaN(v) ? "—" : Math.round(v).toLocaleString("en-IN"));

function modeColor(m) {
  return { emergency:"#ef4444", healing:"#8b5cf6", micro_rest:"#8b5cf6", warning:"#f59e0b" }[m] ?? C.green;
}
function modeLabel(m) {
  return { normal:"Operational", warning:"Warning", healing:"Self-Healing", micro_rest:"Micro-Rest", emergency:"Emergency" }[m] ?? "—";
}
function stressColor(si) {
  return si >= 0.85 ? C.red : si >= 0.60 ? C.amber : C.green;
}

// ─── Sub-components ──────────────────────────────────────────────────────────

function Metric({ label, value, unit, color = C.text }) {
  return (
    <div style={{ padding:"10px 10px", background:C.surface, borderRadius:5, border:`1px solid ${C.border}`, flex:1 }}>
      <div style={{ fontSize:9, color:C.muted, textTransform:"uppercase", letterSpacing:"0.06em", marginBottom:4 }}>{label}</div>
      <div style={{ display:"flex", alignItems:"baseline", gap:3 }}>
        <span style={{ fontSize:18, fontWeight:700, color, fontFamily:MONO, fontVariantNumeric:"tabular-nums" }}>{value}</span>
        {unit && <span style={{ fontSize:10, color:C.muted }}>{unit}</span>}
      </div>
    </div>
  );
}

function SoCGauge({ soc = 0, soh = 100 }) {
  const pct = Math.max(0, Math.min(100, soc));
  const r = 66, cx = 78, cy = 80;
  const sa = 145, sw = 250;
  const toRad = d => d * Math.PI / 180;
  const arc = (a1, a2) => {
    const x1 = cx+r*Math.cos(toRad(a1)), y1 = cy+r*Math.sin(toRad(a1));
    const x2 = cx+r*Math.cos(toRad(a2)), y2 = cy+r*Math.sin(toRad(a2));
    return `M ${x1} ${y1} A ${r} ${r} 0 ${a2-a1>180?1:0} 1 ${x2} ${y2}`;
  };
  const ea  = sa + (pct/100)*sw;
  const col = pct > 50 ? C.green : pct > 20 ? C.amber : C.red;
  const ticks = [0,.25,.5,.75,1].map(f => {
    const a = sa + f*sw, ri = r-8, ro = r+2;
    return { x1:cx+ri*Math.cos(toRad(a)), y1:cy+ri*Math.sin(toRad(a)), x2:cx+ro*Math.cos(toRad(a)), y2:cy+ro*Math.sin(toRad(a)) };
  });
  return (
    <svg viewBox="0 0 156 144" style={{ width:"100%", maxWidth:190, display:"block", margin:"0 auto" }}>
      <path d={arc(sa, sa+sw)} fill="none" stroke={C.border} strokeWidth={9} strokeLinecap="butt"/>
      {pct>0 && <path d={arc(sa, Math.min(ea, sa+sw))} fill="none" stroke={col} strokeWidth={9} strokeLinecap="butt"/>}
      {ticks.map((tk,i) => <line key={i} {...tk} stroke={C.dim} strokeWidth={1.5}/>)}
      <text x={cx} y={cy-6}  textAnchor="middle" fill={C.text}  fontSize={30} fontWeight={700} fontFamily={MONO} style={{fontVariantNumeric:"tabular-nums"}}>{Math.round(pct)}</text>
      <text x={cx} y={cy+10} textAnchor="middle" fill={C.muted} fontSize={9}  letterSpacing="0.08em">STATE OF CHARGE %</text>
      <text x={cx} y={cy+24} textAnchor="middle" fill={col}     fontSize={10} fontWeight={500} fontFamily={MONO}>SoH {fmt(soh,1)} %</text>
    </svg>
  );
}

function BarMetric({ label, value, max=100, color=C.blue, valueLabel }) {
  const pct = Math.max(0, Math.min(100, (value/max)*100));
  return (
    <div style={{ marginBottom:9 }}>
      <div style={{ display:"flex", justifyContent:"space-between", marginBottom:3 }}>
        <span style={{ fontSize:10, color:C.muted }}>{label}</span>
        <span style={{ fontSize:11, color, fontFamily:MONO }}>{valueLabel ?? fmt(value,2)}</span>
      </div>
      <div style={{ height:4, background:C.border, borderRadius:2 }}>
        <div style={{ height:"100%", width:`${pct}%`, background:color, borderRadius:2, transition:"width 0.4s" }}/>
      </div>
    </div>
  );
}

function CellGrid({ cells = [], minV = 2.5, maxV = 4.2 }) {
  const list = cells.length ? cells : Array(12).fill(null);
  return (
    <div style={{ display:"grid", gridTemplateColumns:"repeat(6,1fr)", gap:3 }}>
      {list.map((v,i) => {
        const pct   = v==null ? 0.5 : Math.max(0, Math.min(1,(v-minV)/(maxV-minV)));
        const color = pct>.5 ? C.green : pct>.25 ? C.amber : C.red;
        return (
          <div key={i} style={{
            padding:"5px 2px", textAlign:"center",
            background:C.surface, border:`1px solid ${C.border}`,
            borderRadius:4, borderBottom:`2px solid ${v==null?C.dim:color}`,
          }}>
            <div style={{ fontSize:8, color:C.muted, marginBottom:1 }}>C{String(i+1).padStart(2,"0")}</div>
            <div style={{ fontSize:10, color:C.text, fontFamily:MONO }}>{v==null?"—":v.toFixed(3)}</div>
          </div>
        );
      })}
    </div>
  );
}

function HealingEntry({ a, i }) {
  const pc = (a.priority<2) ? C.red : (a.priority<4) ? C.amber : C.purple;
  return (
    <div style={{
      display:"flex", gap:8, padding:"7px 12px",
      borderBottom:`1px solid ${C.border}`,
      background: i%2 ? `${C.surface}80` : "transparent",
    }}>
      <div style={{ width:3, borderRadius:2, background:pc, flexShrink:0 }}/>
      <div style={{ flex:1, minWidth:0 }}>
        <div style={{ fontSize:11, color:C.text, lineHeight:1.4 }}>{a.trigger_reason ?? a.reason ?? a}</div>
        <div style={{ fontSize:9, color:C.muted, marginTop:2, fontFamily:MONO }}>
          {a.action_type ?? a.type ?? "AI intervention"}
        </div>
      </div>
    </div>
  );
}

function ChartTip({ active, payload, label, unit="" }) {
  if (!active || !payload?.length) return null;
  return (
    <div style={{ background:C.cardHi, border:`1px solid ${C.border}`, borderRadius:5, padding:"7px 10px", fontSize:11 }}>
      {payload.map((p,i) => (
        <div key={i} style={{ color:p.color, fontFamily:MONO }}>{fmt(p.value,3)} {unit}</div>
      ))}
    </div>
  );
}

// Pulsing dot for live/scanning indicators
function Dot({ color, pulse=false }) {
  return (
    <div style={{
      width:7, height:7, borderRadius:"50%", background:color, flexShrink:0,
      animation: pulse ? "blink 1.6s ease-in-out infinite" : "none",
    }}/>
  );
}

// ─── Main App ────────────────────────────────────────────────────────────────
export default function VoltGuardDashboard() {
  // WebSocket
  const [wsStatus, setWsStatus] = useState("connecting");
  // Data
  const [latest,  setLatest]   = useState(null);
  const [history, setHistory]  = useState([]);
  const [healLog, setHealLog]  = useState([]);
  // UI
  const [vehicle,   setVehicle]   = useState(VEHICLES[0]);
  const [tab,       setTab]       = useState("voltage");
  const [showDrop,  setShowDrop]  = useState(false);
  const [clockStr,  setClockStr]  = useState("");
  // Mode & scenario
  const [appMode,    setAppMode]   = useState("demo");  // "demo" | "live"
  const [scenario,   setScenario]  = useState("normal");
  const [liveStatus, setLiveStatus]= useState("idle");  // idle/scanning/waiting/connected
  const [liveInfo,   setLiveInfo]  = useState({});
  const [liveLog,    setLiveLog]   = useState([]);

  const wsRef    = useRef(null);
  const retryRef = useRef(null);

  // ── Clock ─────────────────────────────────────────────────────────────
  useEffect(() => {
    const tick = () => setClockStr(new Date().toLocaleTimeString("en-IN", { hour12:false }));
    tick();
    const iv = setInterval(tick, 1000);
    return () => clearInterval(iv);
  }, []);

  // ── WebSocket ─────────────────────────────────────────────────────────
  const connect = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) return;
    setWsStatus("connecting");
    const ws = new WebSocket("ws://localhost:8000/ws/bms");
    wsRef.current = ws;

    ws.onopen = () => setWsStatus("live");

    ws.onmessage = e => {
      try {
        const d = JSON.parse(e.data);

        // ── Control messages ────────────────────────────────────────
        if (d.type === "vehicle_changed")  return;
        if (d.type === "error")            return;
        if (d.type === "scenario_changed") { setScenario(d.scenario); return; }
        if (d.type === "mode_changed") {
          setAppMode(d.mode);
          if (d.mode === "live") setLiveStatus("scanning");
          return;
        }
        if (d.type === "live_status") {
          setLiveStatus(d.status ?? "waiting");
          if (d.info)  setLiveInfo(d.info);
          if (d.log)   setLiveLog(d.log);
          return;
        }

        // ── Telemetry frame ─────────────────────────────────────────
        const s  = d.sensor      ?? {};
        const es = d.estimation  ?? {};
        const p  = d.prediction  ?? {};
        const c  = d.control     ?? {};
        const dg = d.degradation ?? {};
        const sy = d.system      ?? {};

        const frame = {
          t:          d.timestamp,
          packV:      s.pack_voltage,
          packI:      s.pack_current,
          temp:       s.temperature,
          cellV:      s.cell_voltages ?? [],
          dataSource: s.data_source,
          soc:        es.soc_pct ?? (es.soc != null ? es.soc*100 : null),
          ocv:        es.ocv,
          vrc1:       es.v_rc1,
          innov:      es.innovation,
          intRes:     es.internal_resistance,
          conf:       es.confidence,
          energyKwh:  es.energy_remaining_kwh,
          rangeKm:    es.estimated_range_km,
          stress:     p.stress_index,
          tempFC:     p.temp_prediction_60s,
          degRate:    p.degradation_rate,
          rul:        p.remaining_useful_life,
          risk:       p.risk_level,
          soh:        dg.soh_pct,
          cycles:     dg.cycle_count,
          ahTotal:    dg.total_ah_throughput,
          mode:       c.mode,
          powerLim:   c.power_limit_pct,
          cooling:    c.cooling_duty,
          balancing:  c.balancing,
          microRest:  c.micro_rest,
          actions:    c.active_actions ?? [],
          appMode:    sy.app_mode,
          scenario:   sy.scenario,
          liveStatus: sy.live_status,
        };

        setLatest(frame);
        setHistory(prev => {
          const n = [...prev, frame];
          return n.length > 240 ? n.slice(n.length - 240) : n;
        });

        if (frame.actions.length) {
          setHealLog(prev => {
            const entries = frame.actions.map((a, i) => ({
              trigger_reason: a,
              action_type: "AI Decision",
              priority: i + 1,
            }));
            return [...entries, ...prev].slice(0, 40);
          });
        }
      } catch (_) {}
    };

    ws.onclose  = () => { setWsStatus("disconnected"); retryRef.current = setTimeout(connect, 4000); };
    ws.onerror  = () => setWsStatus("disconnected");
  }, []);

  useEffect(() => {
    connect();
    return () => { clearTimeout(retryRef.current); wsRef.current?.close(); };
  }, [connect]);

  // ── Vehicle selection ─────────────────────────────────────────────────
  const selectVehicle = v => {
    setVehicle(v); setShowDrop(false); setHistory([]); setHealLog([]);
    if (wsRef.current?.readyState === WebSocket.OPEN)
      wsRef.current.send(JSON.stringify({ action:"set_vehicle", vehicle_id:v.id }));
  };

  // ── Scenario selection ────────────────────────────────────────────────
  const selectScenario = sid => {
    setScenario(sid); setHistory([]); setHealLog([]);
    if (wsRef.current?.readyState === WebSocket.OPEN)
      wsRef.current.send(JSON.stringify({ action:"set_scenario", scenario:sid }));
  };

  // ── Mode switch ───────────────────────────────────────────────────────
  const switchMode = mode => {
    setAppMode(mode);
    if (mode === "live") { setLiveStatus("scanning"); setLiveLog([]); setLiveInfo({}); }
    if (mode === "demo") { setLiveStatus("idle"); }
    if (wsRef.current?.readyState === WebSocket.OPEN)
      wsRef.current.send(JSON.stringify({ action:"set_mode", mode }));
  };

  // ── Chart data ────────────────────────────────────────────────────────
  const chartData = useMemo(() => history.slice(-120).map((f, i) => ({
    i,
    voltage:     f.packV,
    current:     f.packI,
    temperature: f.temp,
    stress:      f.stress != null ? f.stress * 100 : null,
    soc:         f.soc,
  })), [history]);

  const L   = latest ?? {};
  const MC  = modeColor(L.mode);
  const ML  = modeLabel(L.mode);

  const tabCfg = {
    voltage:     { key:"voltage",     label:"Pack Voltage",     unit:"V",   color:C.blue,   refV:null, refL:null   },
    current:     { key:"current",     label:"Pack Current",     unit:"A",   color:C.amber,  refV:null, refL:null   },
    temperature: { key:"temperature", label:"Cell Temperature", unit:"°C",  color:C.red,    refV:40,   refL:"40°C" },
    stress:      { key:"stress",      label:"Stress Index",     unit:"%",   color:C.purple, refV:60,   refL:"60%"  },
  };
  const tc = tabCfg[tab];

  const wsInd = {
    live:         { c:C.green, l:"LIVE"       },
    connecting:   { c:C.amber, l:"CONNECTING" },
    disconnected: { c:C.red,   l:"OFFLINE"    },
  }[wsStatus];

  const isLFP  = vehicle.sub.includes("LFP");
  const activeSc = SCENARIOS.find(s => s.id === scenario) ?? SCENARIOS[0];

  // ─────────────────────────────────────────────────────────────────────
  return (
    <div style={{ fontFamily:SANS, background:C.bg, color:C.text, minHeight:"100vh", display:"flex", flexDirection:"column" }}>
      <style>{`
        *, *::before, *::after { box-sizing:border-box; margin:0; padding:0; }
        body { background:${C.bg}; overflow-x:hidden; }
        ::-webkit-scrollbar { width:4px; }
        ::-webkit-scrollbar-track { background:${C.surface}; }
        ::-webkit-scrollbar-thumb { background:${C.border}; border-radius:2px; }
        @keyframes blink { 0%,100%{opacity:1} 50%{opacity:0.3} }
        @keyframes scan  { 0%{opacity:0.4} 50%{opacity:1} 100%{opacity:0.4} }
        button { font-family:${SANS}; }
      `}</style>

      {/* ── HEADER ──────────────────────────────────────────────────────── */}
      <header style={{
        display:"flex", alignItems:"center", justifyContent:"space-between",
        padding:"0 18px", height:50, flexShrink:0,
        background:C.surface, borderBottom:`1px solid ${C.border}`,
      }}>
        {/* Left: brand + vehicle + mode toggle */}
        <div style={{ display:"flex", alignItems:"center", gap:14 }}>

          {/* Brand */}
          <div style={{ display:"flex", alignItems:"center", gap:7 }}>
            <svg width="18" height="18" viewBox="0 0 20 20" fill="none">
              <rect x="1" y="5" width="16" height="10" rx="2" stroke={C.blue} strokeWidth="1.5"/>
              <rect x="3" y="7.5" width="6" height="5" rx="1" fill={C.blue}/>
              <rect x="17" y="8.5" width="2" height="3" rx="0.5" fill={C.muted}/>
            </svg>
            <span style={{ fontSize:14, fontWeight:700, letterSpacing:"-0.02em" }}>VoltGuard BMS</span>
            <span style={{ fontSize:9, color:C.muted, background:C.card, border:`1px solid ${C.border}`, padding:"1px 5px", borderRadius:3, letterSpacing:"0.05em" }}>v2.1</span>
          </div>

          <div style={{ width:1, height:22, background:C.border }}/>

          {/* Vehicle selector */}
          <div style={{ position:"relative" }}>
            <button onClick={() => setShowDrop(v => !v)} style={{
              display:"flex", alignItems:"center", gap:7,
              padding:"5px 10px", background:C.card,
              border:`1px solid ${showDrop ? C.bordHi : C.border}`,
              borderRadius:5, color:C.text, fontSize:11, cursor:"pointer",
            }}>
              <span style={{ color:C.muted, fontSize:9, textTransform:"uppercase", letterSpacing:"0.05em" }}>Vehicle</span>
              <span style={{ fontWeight:600 }}>{vehicle.name}</span>
              <span style={{ color:C.muted, fontSize:9 }}>{vehicle.sub}</span>
              <svg width="10" height="10" viewBox="0 0 10 10" fill="none">
                <path d="M1 3l4 4 4-4" stroke={C.muted} strokeWidth="1.5" strokeLinecap="round"/>
              </svg>
            </button>

            {showDrop && (
              <div style={{
                position:"absolute", top:"calc(100% + 4px)", left:0, zIndex:200,
                background:C.card, border:`1px solid ${C.bordHi}`, borderRadius:6,
                minWidth:300, boxShadow:"0 8px 32px rgba(0,0,0,0.6)", overflow:"hidden",
              }}>
                {["car","scooter"].map(type => (
                  <div key={type}>
                    <div style={{ padding:"5px 12px", fontSize:8, color:C.muted, textTransform:"uppercase", letterSpacing:"0.08em", background:C.surface, borderBottom:`1px solid ${C.border}` }}>
                      {type === "car" ? "Electric Cars" : "Electric Two-Wheelers"}
                    </div>
                    {VEHICLES.filter(v => v.type === type).map(v => (
                      <div key={v.id} onClick={() => selectVehicle(v)}
                        style={{
                          display:"flex", justifyContent:"space-between", alignItems:"center",
                          padding:"8px 12px", cursor:"pointer",
                          background: v.id === vehicle.id ? C.cardHi : "transparent",
                          borderBottom:`1px solid ${C.border}`,
                        }}
                        onMouseEnter={e => e.currentTarget.style.background = C.cardHi}
                        onMouseLeave={e => e.currentTarget.style.background = v.id===vehicle.id ? C.cardHi : "transparent"}
                      >
                        <div>
                          <div style={{ fontSize:12, fontWeight:600, color: v.id===vehicle.id ? C.blue : C.text }}>{v.name}</div>
                          <div style={{ fontSize:9, color:C.muted, marginTop:1 }}>{v.sub}</div>
                        </div>
                        {v.id===vehicle.id && <div style={{ width:5, height:5, borderRadius:"50%", background:C.blue }}/>}
                      </div>
                    ))}
                  </div>
                ))}
              </div>
            )}
          </div>

          <div style={{ width:1, height:22, background:C.border }}/>

          {/* DEMO / LIVE toggle */}
          <div style={{ display:"flex", borderRadius:4, border:`1px solid ${C.border}`, overflow:"hidden" }}>
            {[
              { m:"demo", l:"DEMO" },
              { m:"live", l:"LIVE" },
            ].map(({ m, l }) => {
              const isActive = appMode === m;
              const liveColor = liveStatus === "connected" ? C.green : C.amber;
              return (
                <button key={m} onClick={() => switchMode(m)} style={{
                  padding:"4px 14px", fontSize:9, fontWeight:700, letterSpacing:"0.07em",
                  background: isActive ? C.card : "transparent",
                  color: isActive ? (m === "live" ? liveColor : C.blue) : C.dim,
                  border:"none",
                  borderRight: m === "demo" ? `1px solid ${C.border}` : "none",
                  cursor:"pointer",
                }}>
                  {l}
                </button>
              );
            })}
          </div>
        </div>

        {/* Right: WS status + clock */}
        <div style={{ display:"flex", alignItems:"center", gap:14 }}>
          <div style={{ display:"flex", alignItems:"center", gap:6 }}>
            <Dot color={wsInd.c} pulse={wsStatus==="live"}/>
            <span style={{ fontSize:10, color:wsInd.c, fontFamily:MONO, letterSpacing:"0.05em" }}>{wsInd.l}</span>
            {L.dataSource && wsStatus==="live" &&
              <span style={{ fontSize:9, color:C.muted }}>— {L.dataSource}</span>}
          </div>
          <div style={{ width:1, height:18, background:C.border }}/>
          <span style={{ fontSize:11, color:C.muted, fontFamily:MONO }}>{clockStr} IST</span>
        </div>
      </header>

      {/* ── SCENARIO BAR / LIVE CONNECTION BAR ───────────────────────────── */}
      {appMode === "demo" ? (
        <div style={{
          height:46, background:C.surface, borderBottom:`1px solid ${C.border}`,
          display:"flex", alignItems:"center", gap:6, padding:"0 14px", flexShrink:0,
        }}>
          <span style={{ fontSize:8, color:C.dim, textTransform:"uppercase", letterSpacing:"0.09em", marginRight:6, whiteSpace:"nowrap" }}>
            Driving Scenario
          </span>
          {SCENARIOS.map(s => {
            const active = scenario === s.id;
            return (
              <button key={s.id} onClick={() => selectScenario(s.id)} style={{
                display:"flex", flexDirection:"column", alignItems:"flex-start",
                padding:"5px 12px", borderRadius:4, cursor:"pointer",
                background: active ? `${s.color}15` : "transparent",
                border:`1px solid ${active ? s.color+"55" : C.border}`,
                transition:"all 0.15s",
              }}>
                <span style={{ fontSize:10, fontWeight:600, color: active ? s.color : C.muted, lineHeight:1.3 }}>
                  {s.label}
                </span>
                <span style={{ fontSize:8, color:C.dim, lineHeight:1 }}>{s.desc}</span>
              </button>
            );
          })}

          <div style={{ flex:1 }}/>

          {/* Connect real vehicle button */}
          <button onClick={() => switchMode("live")} style={{
            display:"flex", alignItems:"center", gap:7,
            padding:"6px 14px", borderRadius:4, cursor:"pointer",
            background:"transparent",
            border:`1px solid ${C.bordHi}`, color:C.text, fontSize:10, fontWeight:600,
          }}>
            <svg width="12" height="12" viewBox="0 0 14 14" fill="none">
              <circle cx="7" cy="7" r="6" stroke={C.muted} strokeWidth="1.3"/>
              <circle cx="7" cy="7" r="3" fill={C.green}/>
              <circle cx="7" cy="7" r="1.2" fill={C.bg}/>
            </svg>
            Connect Real Vehicle
            <svg width="8" height="8" viewBox="0 0 8 8" fill="none">
              <path d="M1 4h6M4 1l3 3-3 3" stroke={C.muted} strokeWidth="1.2" strokeLinecap="round" strokeLinejoin="round"/>
            </svg>
          </button>
        </div>
      ) : (
        /* Live mode connection bar */
        <div style={{
          height:46, borderBottom:`1px solid ${C.border}`,
          background: liveStatus === "connected" ? `${C.green}09` : `${C.amber}09`,
          display:"flex", alignItems:"center", gap:10, padding:"0 14px", flexShrink:0,
        }}>
          <Dot
            color={liveStatus === "connected" ? C.green : C.amber}
            pulse={liveStatus !== "connected"}
          />
          <div style={{ display:"flex", flexDirection:"column", gap:2 }}>
            <span style={{ fontSize:10, fontWeight:600, color: liveStatus==="connected" ? C.green : C.amber }}>
              {liveStatus === "scanning"  && "Scanning for vehicle ECU..."}
              {liveStatus === "waiting"   && "Waiting — connect OBD2 adapter or CAN interface to vehicle port"}
              {liveStatus === "connected" && `ECU Connected  ·  ${liveInfo.protocol ?? "OBD2"}  ·  ${liveInfo.port ?? ""}`}
              {liveStatus === "idle"      && "Live Mode"}
            </span>
            {liveLog.length > 0 && (
              <span style={{ fontSize:8, color:C.dim, fontFamily:MONO }}>
                {liveLog[liveLog.length - 1]}
              </span>
            )}
          </div>

          {liveStatus === "connected" && liveInfo.baud_rate > 0 && (
            <span style={{ fontSize:9, color:C.muted, fontFamily:MONO, marginLeft:8 }}>
              {liveInfo.baud_rate.toLocaleString()} bps
            </span>
          )}

          {liveStatus === "waiting" && (
            <div style={{ display:"flex", gap:8, marginLeft:8 }}>
              {["OBD2 ELM327", "CAN J1939", "SocketCAN"].map((p, i) => (
                <span key={p} style={{
                  fontSize:8, color:C.dim, fontFamily:MONO,
                  padding:"1px 6px", borderRadius:3,
                  background:C.card, border:`1px solid ${C.border}`,
                  animation:`scan ${1.5+i*0.4}s ease-in-out infinite`,
                }}>
                  {p}
                </span>
              ))}
            </div>
          )}

          <div style={{ flex:1 }}/>

          <span style={{ fontSize:9, color:C.dim }}>
            {liveStatus !== "connected" && "NASA reference data streaming while waiting"}
          </span>

          <button onClick={() => switchMode("demo")} style={{
            padding:"4px 12px", background:"transparent",
            border:`1px solid ${C.border}`, borderRadius:4,
            cursor:"pointer", color:C.muted, fontSize:10,
          }}>
            Back to Demo
          </button>
        </div>
      )}

      {/* System mode alert strip */}
      {L.mode && L.mode !== "normal" && (
        <div style={{
          background:`${MC}12`, borderBottom:`1px solid ${MC}35`,
          padding:"5px 18px", display:"flex", alignItems:"center", gap:10, flexShrink:0,
        }}>
          <Dot color={MC}/>
          <span style={{ fontSize:11, color:MC, fontWeight:600, textTransform:"uppercase", letterSpacing:"0.06em" }}>
            AI System Mode: {ML}
          </span>
          {L.actions?.[0] && <span style={{ fontSize:10, color:C.muted }}>— {L.actions[0]}</span>}
        </div>
      )}

      {showDrop && <div style={{ position:"fixed", inset:0, zIndex:199 }} onClick={() => setShowDrop(false)}/>}

      {/* ── MAIN GRID ────────────────────────────────────────────────────── */}
      <div style={{
        flex:1, display:"grid",
        gridTemplateColumns:"216px 1fr 284px",
        gap:10, padding:"10px 14px",
        overflow:"hidden",
      }}>

        {/* ═══ LEFT ════════════════════════════════════════════════════════ */}
        <div style={{ display:"flex", flexDirection:"column", gap:8, overflow:"hidden" }}>

          {/* SoC Gauge */}
          <div style={{ background:C.card, border:`1px solid ${C.border}`, borderRadius:7, padding:"12px 8px 8px" }}>
            <SoCGauge soc={L.soc ?? 0} soh={L.soh ?? 100}/>
            <div style={{ display:"flex", gap:5, marginTop:8, padding:"0 4px" }}>
              <div style={{ flex:1, textAlign:"center", padding:"5px 3px", background:C.surface, borderRadius:4 }}>
                <div style={{ fontSize:8, color:C.muted, textTransform:"uppercase", letterSpacing:"0.05em" }}>Energy</div>
                <div style={{ fontSize:13, fontWeight:700, fontFamily:MONO, color:C.text, marginTop:2 }}>
                  {fmt(L.energyKwh,1)}<span style={{ fontSize:9, color:C.muted }}> kWh</span>
                </div>
              </div>
              <div style={{ flex:1, textAlign:"center", padding:"5px 3px", background:C.surface, borderRadius:4 }}>
                <div style={{ fontSize:8, color:C.muted, textTransform:"uppercase", letterSpacing:"0.05em" }}>Range</div>
                <div style={{ fontSize:13, fontWeight:700, fontFamily:MONO, color:C.text, marginTop:2 }}>
                  {fmtI(L.rangeKm)}<span style={{ fontSize:9, color:C.muted }}> km</span>
                </div>
              </div>
            </div>
          </div>

          {/* Pack measurements */}
          <div style={{ background:C.card, border:`1px solid ${C.border}`, borderRadius:7, padding:9 }}>
            <div style={{ fontSize:8, color:C.muted, textTransform:"uppercase", letterSpacing:"0.07em", marginBottom:7 }}>
              Pack Measurements
            </div>
            <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:5 }}>
              <Metric label="Voltage"     value={fmt(L.packV,1)} unit="V"  color={C.blue}/>
              <Metric label="Current"     value={fmt(L.packI,1)} unit="A"  color={L.packI>0?C.amber:C.teal}/>
              <Metric label="Power (|kW|)" value={L.packV!=null&&L.packI!=null ? fmt(Math.abs(L.packV*L.packI/1000),2):"—"} unit="kW" color={C.purple}/>
              <Metric label="Temperature" value={fmt(L.temp,1)} unit="°C" color={L.temp>42?C.red:L.temp>35?C.amber:C.text}/>
            </div>
          </div>

          {/* Battery health */}
          <div style={{ background:C.card, border:`1px solid ${C.border}`, borderRadius:7, padding:9 }}>
            <div style={{ fontSize:8, color:C.muted, textTransform:"uppercase", letterSpacing:"0.07em", marginBottom:7 }}>
              Battery Health
            </div>
            <BarMetric label="State of Health (SoH)" value={L.soh??100} max={100} color={C.green} valueLabel={`${fmt(L.soh,1)} %`}/>
            <BarMetric label="Available Power" value={L.powerLim??100} max={100} color={L.powerLim<80?C.amber:C.blue} valueLabel={`${fmt(L.powerLim,0)} %`}/>
            <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:5, marginTop:5 }}>
              <div style={{ padding:"5px 7px", background:C.surface, borderRadius:4 }}>
                <div style={{ fontSize:8, color:C.muted }}>Cycles</div>
                <div style={{ fontSize:12, fontFamily:MONO, color:C.text, marginTop:2 }}>{fmt(L.cycles,1)}</div>
              </div>
              <div style={{ padding:"5px 7px", background:C.surface, borderRadius:4 }}>
                <div style={{ fontSize:8, color:C.muted }}>Ah Throughput</div>
                <div style={{ fontSize:12, fontFamily:MONO, color:C.text, marginTop:2 }}>{fmt(L.ahTotal,2)}</div>
              </div>
            </div>
          </div>

          {/* Cell voltage array */}
          <div style={{ background:C.card, border:`1px solid ${C.border}`, borderRadius:7, padding:9, flex:1, overflow:"hidden" }}>
            <div style={{ fontSize:8, color:C.muted, textTransform:"uppercase", letterSpacing:"0.07em", marginBottom:7 }}>
              Cell Voltages — 12 representative cells
            </div>
            <CellGrid cells={L.cellV??[]} minV={isLFP?2.5:2.5} maxV={isLFP?3.65:4.2}/>
            {L.cellV?.length > 0 && (
              <div style={{ display:"flex", justifyContent:"space-between", marginTop:6, fontSize:9, color:C.muted, fontFamily:MONO }}>
                <span>Min {Math.min(...L.cellV).toFixed(3)}V</span>
                <span>Max {Math.max(...L.cellV).toFixed(3)}V</span>
                <span>Δ {((Math.max(...L.cellV)-Math.min(...L.cellV))*1000).toFixed(1)}mV</span>
              </div>
            )}
          </div>
        </div>

        {/* ═══ CENTER ══════════════════════════════════════════════════════ */}
        <div style={{ display:"flex", flexDirection:"column", gap:8, overflow:"hidden" }}>

          {/* Tabbed waveform chart */}
          <div style={{ background:C.card, border:`1px solid ${C.border}`, borderRadius:7, display:"flex", flexDirection:"column", flex:2.2, overflow:"hidden" }}>
            <div style={{ display:"flex", borderBottom:`1px solid ${C.border}`, flexShrink:0 }}>
              {Object.entries(tabCfg).map(([k, cfg]) => (
                <button key={k} onClick={() => setTab(k)} style={{
                  flex:1, padding:"8px 4px", fontSize:10,
                  fontWeight: tab===k ? 700 : 400,
                  color:      tab===k ? cfg.color : C.muted,
                  background:"transparent", border:"none",
                  borderBottom: tab===k ? `2px solid ${cfg.color}` : "2px solid transparent",
                  cursor:"pointer",
                }}>
                  {cfg.label}
                </button>
              ))}
            </div>
            <div style={{ flex:1, display:"flex", minHeight:0 }}>
              <div style={{
                writingMode:"vertical-rl", transform:"rotate(180deg)",
                fontSize:8, color:C.muted, textTransform:"uppercase", letterSpacing:"0.07em",
                padding:"6px 3px", flexShrink:0, textAlign:"center",
              }}>
                {tc.label} ({tc.unit})
              </div>
              <div style={{ flex:1, minWidth:0, minHeight:200, padding:"6px 6px 4px 0" }}>
                <ResponsiveContainer width="100%" height="100%" minHeight={200}>
                  <AreaChart data={chartData} margin={{ top:8, right:6, left:-6, bottom:0 }}>
                    <defs>
                      <linearGradient id="wg" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="0%"  stopColor={tc.color} stopOpacity={0.18}/>
                        <stop offset="90%" stopColor={tc.color} stopOpacity={0}/>
                      </linearGradient>
                    </defs>
                    <CartesianGrid strokeDasharray="2 5" stroke={C.border} vertical={false}/>
                    <XAxis dataKey="i" tick={false} axisLine={{ stroke:C.border }} tickLine={false}/>
                    <YAxis tick={{ fontSize:9, fill:C.muted }} tickLine={false} axisLine={false}
                      domain={tc.key==="stress" ? [0,100] : ['auto', 'auto']}
                      padding={{ top:8, bottom:4 }} width={38}/>
                    <Tooltip content={<ChartTip unit={tc.unit}/>}/>
                    {tc.refV!=null && (
                      <ReferenceLine y={tc.refV} stroke={`${C.amber}70`} strokeDasharray="4 4"
                        label={{ value:tc.refL, fill:C.amber, fontSize:8, position:"right" }}/>
                    )}
                    <Area type="monotone" dataKey={tc.key} stroke={tc.color} fill="url(#wg)"
                      strokeWidth={1.8} dot={false} isAnimationActive={false} connectNulls/>
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* SoC + Temperature dual trend */}
          <div style={{ background:C.card, border:`1px solid ${C.border}`, borderRadius:7, flex:1.2, display:"flex", flexDirection:"column", overflow:"hidden" }}>
            <div style={{ padding:"7px 12px", borderBottom:`1px solid ${C.border}`, display:"flex", alignItems:"center", justifyContent:"space-between", flexShrink:0 }}>
              <span style={{ fontSize:9, color:C.muted, textTransform:"uppercase", letterSpacing:"0.07em" }}>
                SoC &amp; Temperature Trend
              </span>
              <div style={{ display:"flex", gap:14 }}>
                {[{ c:C.green, l:"SoC (%)" },{ c:C.red, l:"Temp (°C)" }].map(({ c,l }) => (
                  <div key={l} style={{ display:"flex", alignItems:"center", gap:4 }}>
                    <div style={{ width:14, height:2, background:c }}/>
                    <span style={{ fontSize:9, color:C.muted }}>{l}</span>
                  </div>
                ))}
              </div>
            </div>
            <div style={{ flex:1, padding:"4px 6px 4px 0", minHeight:0 }}>
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={chartData} margin={{ top:4, right:6, left:-6, bottom:0 }}>
                  <CartesianGrid strokeDasharray="2 5" stroke={C.border} vertical={false}/>
                  <XAxis dataKey="i" tick={false} axisLine={{ stroke:C.border }} tickLine={false}/>
                  <YAxis yAxisId="soc" domain={[0,100]} tick={{ fontSize:9, fill:C.muted }} tickLine={false} axisLine={false} width={34}/>
                  <YAxis yAxisId="tmp" orientation="right" tick={{ fontSize:9, fill:C.muted }} tickLine={false} axisLine={false} width={34}/>
                  <Tooltip content={<ChartTip unit=""/>}/>
                  <Line yAxisId="soc" type="monotone" dataKey="soc"         stroke={C.green} strokeWidth={1.5} dot={false} isAnimationActive={false}/>
                  <Line yAxisId="tmp" type="monotone" dataKey="temperature" stroke={C.red}   strokeWidth={1.5} dot={false} isAnimationActive={false}/>
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>

        {/* ═══ RIGHT ═══════════════════════════════════════════════════════ */}
        <div style={{ display:"flex", flexDirection:"column", gap:8, overflow:"hidden" }}>

          {/* System mode */}
          <div style={{ background:C.card, border:`1px solid ${C.border}`, borderRadius:7, padding:"10px 12px", flexShrink:0 }}>
            <div style={{ fontSize:8, color:C.muted, textTransform:"uppercase", letterSpacing:"0.07em", marginBottom:7 }}>
              System Mode
              {appMode === "demo" && (
                <span style={{ color:activeSc.color, marginLeft:8, fontWeight:600 }}>
                  · {activeSc.label}
                </span>
              )}
              {appMode === "live" && (
                <span style={{ color: liveStatus==="connected" ? C.green : C.amber, marginLeft:8, fontWeight:600 }}>
                  · {liveStatus === "connected" ? `LIVE ${liveInfo.protocol ?? ""}` : "LIVE — WAITING"}
                </span>
              )}
            </div>
            <div style={{
              display:"flex", alignItems:"center", gap:9,
              padding:"9px 11px", borderRadius:5,
              background:`${MC}10`, border:`1px solid ${MC}35`,
            }}>
              <Dot color={MC} pulse={L.mode !== "normal"}/>
              <div>
                <div style={{ fontSize:13, fontWeight:700, color:MC }}>{ML}</div>
                {L.actions?.[0] && <div style={{ fontSize:9, color:C.muted, marginTop:1 }}>{L.actions[0]}</div>}
              </div>
            </div>
            <div style={{ display:"flex", gap:5, marginTop:7 }}>
              {[
                { l:"Balancing", a:L.balancing,           c:C.teal   },
                { l:"Micro-Rest",a:L.microRest,           c:C.purple },
                { l:"Cooling+",  a:(L.cooling??0)>0.7,   c:C.blue   },
              ].map(({ l,a,c }) => (
                <div key={l} style={{
                  flex:1, padding:"4px 3px", textAlign:"center",
                  background: a ? `${c}15` : C.surface,
                  border:`1px solid ${a ? c+"45" : C.border}`,
                  borderRadius:3, fontSize:8, color:a?c:C.dim,
                  textTransform:"uppercase", letterSpacing:"0.04em",
                }}>
                  {l}
                </div>
              ))}
            </div>
          </div>

          {/* AI Predictive Engine */}
          <div style={{ background:C.card, border:`1px solid ${C.border}`, borderRadius:7, padding:"10px 12px", flexShrink:0 }}>
            <div style={{ fontSize:8, color:C.muted, textTransform:"uppercase", letterSpacing:"0.07em", marginBottom:9 }}>
              AI Predictive Engine
              <span style={{ color:C.dim, fontWeight:400 }}> · XGBoost (4 models)</span>
            </div>
            <BarMetric
              label="Stress Index"
              value={(L.stress??0)*100} max={100}
              color={stressColor(L.stress??0)}
              valueLabel={`${fmt((L.stress??0)*100,1)} %`}
            />
            <BarMetric
              label={`Risk Level: ${(L.risk??"normal").toUpperCase()}`}
              value={{ normal:25, warning:65, critical:95 }[L.risk??"normal"]??25}
              max={100}
              color={{ normal:C.green, warning:C.amber, critical:C.red }[L.risk??"normal"]}
              valueLabel={(L.risk??"normal").toUpperCase()}
            />
            <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:5, marginTop:9 }}>
              <div style={{ padding:"7px 8px", background:C.surface, borderRadius:5 }}>
                <div style={{ fontSize:8, color:C.muted, marginBottom:3 }}>Temp Forecast +60s</div>
                <div style={{ fontSize:15, fontWeight:700, fontFamily:MONO, color:(L.tempFC??0)>42?C.amber:C.text }}>
                  {fmt(L.tempFC,1)}<span style={{ fontSize:9, color:C.muted }}> °C</span>
                </div>
              </div>
              <div style={{ padding:"7px 8px", background:C.surface, borderRadius:5 }}>
                <div style={{ fontSize:8, color:C.muted, marginBottom:3 }}>Degradation Rate</div>
                <div style={{ fontSize:12, fontWeight:700, fontFamily:MONO, color:C.text }}>
                  {L.degRate!=null ? L.degRate.toExponential(2) : "—"}
                  <div style={{ fontSize:8, color:C.muted }}>cap. loss/hr</div>
                </div>
              </div>
            </div>
            <div style={{ padding:"8px 9px", background:C.surface, borderRadius:5, marginTop:5 }}>
              <div style={{ fontSize:8, color:C.muted, marginBottom:3 }}>Remaining Useful Life (est.)</div>
              <div style={{ display:"flex", alignItems:"baseline", gap:4 }}>
                <span style={{ fontSize:20, fontWeight:700, fontFamily:MONO, color:(L.rul??9999)<500?C.amber:C.green }}>
                  {fmtI(L.rul)}
                </span>
                <span style={{ fontSize:9, color:C.muted }}>cycles</span>
              </div>
            </div>
          </div>

          {/* EKF State */}
          <div style={{ background:C.card, border:`1px solid ${C.border}`, borderRadius:7, padding:"10px 12px", flexShrink:0 }}>
            <div style={{ fontSize:8, color:C.muted, textTransform:"uppercase", letterSpacing:"0.07em", marginBottom:7 }}>
              Extended Kalman Filter State
              <span style={{ color:C.dim, fontWeight:400 }}> · 1RC Thevenin Model</span>
            </div>
            <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", borderTop:`1px solid ${C.border}` }}>
              {[
                { l:"OCV",             v:fmt(L.ocv,4),                 u:"V"  },
                { l:"V_RC1 (polar)",   v:fmt(L.vrc1,4),                u:"V"  },
                { l:"Innovation (ε)",  v:fmt(L.innov,4),               u:"V"  },
                { l:"Int. Resistance", v:fmt((L.intRes??0)*1000,2),     u:"mΩ" },
              ].map(({ l,v,u }) => (
                <div key={l} style={{ padding:"6px 7px", borderRight:`1px solid ${C.border}`, borderBottom:`1px solid ${C.border}` }}>
                  <div style={{ fontSize:8, color:C.muted, marginBottom:2 }}>{l}</div>
                  <div style={{ fontSize:11, fontFamily:MONO, color:C.text, fontVariantNumeric:"tabular-nums" }}>
                    {v} <span style={{ fontSize:8, color:C.dim }}>{u}</span>
                  </div>
                </div>
              ))}
            </div>
            <div style={{ marginTop:7 }}>
              <BarMetric
                label="Estimation Confidence"
                value={(L.conf??0.96)*100} max={100} color={C.blue}
                valueLabel={`${fmt((L.conf??0.96)*100,1)} %`}
              />
            </div>
          </div>

          {/* AI Intervention Log */}
          <div style={{ background:C.card, border:`1px solid ${C.border}`, borderRadius:7, display:"flex", flexDirection:"column", flex:1, overflow:"hidden" }}>
            <div style={{
              padding:"7px 12px", borderBottom:`1px solid ${C.border}`,
              display:"flex", alignItems:"center", justifyContent:"space-between", flexShrink:0,
            }}>
              <span style={{ fontSize:8, color:C.muted, textTransform:"uppercase", letterSpacing:"0.07em" }}>
                AI Intervention Log
              </span>
              <span style={{
                fontSize:9, fontFamily:MONO,
                color: healLog.length ? C.amber : C.muted,
                background:C.surface, padding:"1px 6px", borderRadius:3,
              }}>
                {healLog.length} events
              </span>
            </div>
            <div style={{ flex:1, overflowY:"auto" }}>
              {healLog.length === 0 ? (
                <div style={{ padding:"16px 12px", color:C.dim, fontSize:11, textAlign:"center", lineHeight:1.6 }}>
                  No interventions triggered.<br/>
                  <span style={{ fontSize:9 }}>AI operating within nominal bounds.</span>
                </div>
              ) : (
                healLog.map((a, i) => <HealingEntry key={i} a={a} i={i}/>)
              )}
            </div>
          </div>
        </div>
      </div>

      {/* ── FOOTER ───────────────────────────────────────────────────────── */}
      <footer style={{
        height:28, borderTop:`1px solid ${C.border}`,
        display:"flex", alignItems:"center", justifyContent:"space-between",
        padding:"0 14px", flexShrink:0, background:C.surface,
      }}>
        <div style={{ display:"flex", gap:10, fontSize:9, color:C.muted, fontFamily:MONO }}>
          <span>{vehicle.name}</span>
          <span>·</span>
          <span>{vehicle.sub}</span>
          {appMode === "demo" && (
            <>
              <span>·</span>
              <span style={{ color:activeSc.color }}>{activeSc.label}</span>
            </>
          )}
          {appMode === "live" && (
            <>
              <span>·</span>
              <span style={{ color: liveStatus==="connected" ? C.green : C.amber }}>
                {liveStatus === "connected" ? `LIVE · ${liveInfo.protocol}` : "LIVE · WAITING"}
              </span>
            </>
          )}
          {L.dataSource && (
            <>
              <span>·</span>
              <span>{L.dataSource}</span>
            </>
          )}
        </div>
        <div style={{ display:"flex", gap:14, fontSize:9, color:C.muted }}>
          {[
            { d:C.green, l:"EKF Active"    },
            { d:C.blue,  l:"XGBoost Live"  },
            { d:C.purple,l:"AI Engine"     },
            { d:wsStatus==="live"?C.green:C.red, l:"WebSocket" },
          ].map(({ d,l }) => (
            <div key={l} style={{ display:"flex", alignItems:"center", gap:4 }}>
              <div style={{ width:4, height:4, borderRadius:"50%", background:d }}/>
              <span>{l}</span>
            </div>
          ))}
          <span style={{ color:C.dim }}>VoltGuard BMS 2.1</span>
        </div>
      </footer>
    </div>
  );
}
