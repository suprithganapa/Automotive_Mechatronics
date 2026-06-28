import React, { useState, useEffect, useCallback, useRef, useMemo } from "react";
import { LineChart, Line, AreaChart, Area, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, ReferenceLine } from "recharts";
import { Battery, Thermometer, Activity, AlertTriangle, Shield, Zap, Clock, Heart, Gauge, ChevronDown, Bell, RotateCcw, Cpu, Radio, TrendingUp, Waves } from "lucide-react";

const OCV_TABLE = { soc: [0,.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95,1], ocv: [2.8,3.25,3.42,3.5,3.55,3.58,3.61,3.63,3.65,3.68,3.7,3.73,3.76,3.8,3.84,3.9,3.96,4.02,4.08,4.13,4.2] };
function interpOCV(soc) { const s = Math.max(0, Math.min(1, soc)); let i = 0; for (; i < OCV_TABLE.soc.length - 1; i++) if (OCV_TABLE.soc[i+1] >= s) break; const t = (s - OCV_TABLE.soc[i]) / (OCV_TABLE.soc[i+1] - OCV_TABLE.soc[i]); return OCV_TABLE.ocv[i] + t * (OCV_TABLE.ocv[i+1] - OCV_TABLE.ocv[i]); }

function generateInitialData() {
  const data = []; let soc = 0.82, temp = 27, t = 0;
  for (let i = 0; i < 120; i++) {
    const phase = i < 40 ? 'urban' : i < 80 ? 'highway' : 'urban';
    const current = phase === 'highway' ? 55 + 12*Math.sin(i*0.15) + (Math.random()-0.5)*6 : 22 + 18*Math.sin(i*0.2) + 12*Math.max(0,Math.sin(i*0.35)) + (Math.random()-0.5)*5;
    soc -= current * 0.5 / (3600 * 20); soc = Math.max(0.05, Math.min(0.98, soc));
    const heat = current*current*0.025*96/1200, cool = 0.008*(temp-25); temp += (heat - cool)*0.5 + (Math.random()-0.5)*0.08; temp = Math.max(20, Math.min(60, temp));
    const cellV = interpOCV(soc) - current/4*0.025; const packV = cellV * 96;
    const cRate = Math.abs(current)/20, tempStress = 1/(1+Math.exp(-(temp-40)/5)), crStress = Math.min(1,(cRate/2)**1.5);
    const stress = 0.3*tempStress + 0.3*crStress + 0.2*4*(soc-0.5)**2 + 0.2*Math.random()*0.3;
    t += 0.5;
    data.push({ time: Math.round(t), timeLabel: `${Math.floor(t/60)}:${String(Math.floor(t%60)).padStart(2,'0')}`, soc: Math.round(soc*1000)/10, voltage: Math.round(packV*10)/10, current: Math.round(current*10)/10, temperature: Math.round(temp*10)/10, cellV: Math.round(cellV*1000)/1000, power: Math.round(packV*current/100)/10, stress: Math.round(stress*1000)/1000, phase });
  }
  return data;
}

const MODE_STYLES = {
  normal: { bg: '#0d2818', border: '#166534', text: '#4ade80', label: 'Operational' },
  warning: { bg: '#2d1f05', border: '#92400e', text: '#fbbf24', label: 'Warning' },
  healing: { bg: '#1e1040', border: '#6d28d9', text: '#a78bfa', label: 'Self-healing' },
  emergency: { bg: '#2d0a0a', border: '#991b1b', text: '#f87171', label: 'Emergency' },
};

function SocGauge({ value, health }) {
  const r = 62, cx = 72, cy = 74, startAngle = 140, endAngle = 400;
  const range = endAngle - startAngle;
  const angle = startAngle + (value / 100) * range;
  const toRad = d => d * Math.PI / 180;
  const arcPath = (start, end) => {
    const x1 = cx + r * Math.cos(toRad(start)), y1 = cy + r * Math.sin(toRad(start));
    const x2 = cx + r * Math.cos(toRad(end)), y2 = cy + r * Math.sin(toRad(end));
    const large = end - start > 180 ? 1 : 0;
    return `M ${x1} ${y1} A ${r} ${r} 0 ${large} 1 ${x2} ${y2}`;
  };
  const color = value > 50 ? '#10b981' : value > 20 ? '#f59e0b' : '#ef4444';
  return (
    <svg viewBox="0 0 144 130" style={{width:'100%',maxWidth:200}}>
      <path d={arcPath(startAngle, endAngle)} fill="none" stroke="#1e293b" strokeWidth="10" strokeLinecap="round"/>
      {value > 0 && <path d={arcPath(startAngle, Math.min(angle, endAngle))} fill="none" stroke={color} strokeWidth="10" strokeLinecap="round" style={{filter:`drop-shadow(0 0 6px ${color}40)`}}/>}
      <text x={cx} y={cy-4} textAnchor="middle" fill="#f1f5f9" fontSize="28" fontWeight="500" style={{fontVariantNumeric:'tabular-nums'}}>{Math.round(value)}%</text>
      <text x={cx} y={cy+14} textAnchor="middle" fill="#64748b" fontSize="10" letterSpacing="0.5">STATE OF CHARGE</text>
      <text x={cx} y={cy+28} textAnchor="middle" fill={color} fontSize="11" fontWeight="500">{health}% healthy</text>
    </svg>
  );
}

function MetricCard({ icon: Icon, label, value, unit, trend, color = '#94a3b8', small }) {
  return (
    <div style={{padding: small ? '10px 12px' : '14px 16px', background:'#0f172a', borderRadius:10, border:'1px solid #1e293b', flex:1, minWidth: small ? 100 : 130}}>
      <div style={{display:'flex',alignItems:'center',gap:6,marginBottom:small?4:8}}>
        <Icon size={small?13:14} color={color} strokeWidth={1.8}/>
        <span style={{fontSize:11,color:'#64748b',letterSpacing:0.3,textTransform:'uppercase'}}>{label}</span>
      </div>
      <div style={{display:'flex',alignItems:'baseline',gap:4}}>
        <span style={{fontSize:small?18:22,fontWeight:500,color:'#e2e8f0',fontVariantNumeric:'tabular-nums'}}>{value}</span>
        <span style={{fontSize:11,color:'#64748b'}}>{unit}</span>
      </div>
      {trend !== undefined && <div style={{fontSize:10,color:trend>0?'#f59e0b':'#10b981',marginTop:3}}>{trend > 0 ? '▲' : '▼'} {Math.abs(trend)}</div>}
    </div>
  );
}

function CellGrid({ cells }) {
  return (
    <div style={{display:'grid',gridTemplateColumns:'repeat(6,1fr)',gap:3}}>
      {cells.map((v, i) => {
        const pct = Math.max(0, Math.min(1, (v - 3.2) / (4.2 - 3.2)));
        const hue = pct > 0.5 ? 142 : pct > 0.25 ? 45 : 0;
        const sat = 70 - pct * 20;
        return (
          <div key={i} style={{padding:'5px 3px',background:`hsla(${hue},${sat}%,${20+pct*15}%,0.6)`,borderRadius:4,textAlign:'center',border:'1px solid #1e293b'}}>
            <div style={{fontSize:9,color:'#64748b',marginBottom:1}}>C{i+1}</div>
            <div style={{fontSize:11,color:'#e2e8f0',fontVariantNumeric:'tabular-nums',fontWeight:500}}>{v.toFixed(2)}</div>
          </div>
        );
      })}
    </div>
  );
}

function HealingLog({ actions }) {
  if (!actions.length) return <div style={{padding:16,color:'#475569',fontSize:13,textAlign:'center'}}>No healing actions triggered</div>;
  return (
    <div style={{maxHeight:180,overflowY:'auto'}}>
      {actions.map((a, i) => (
        <div key={i} style={{padding:'8px 12px',borderBottom:'1px solid #1e293b',display:'flex',gap:10,alignItems:'flex-start'}}>
          <div style={{width:6,height:6,borderRadius:'50%',marginTop:6,flexShrink:0,background: a.priority < 2 ? '#ef4444' : a.priority < 4 ? '#f59e0b' : '#8b5cf6'}}/>
          <div style={{flex:1}}>
            <div style={{fontSize:12,color:'#e2e8f0'}}>{a.reason}</div>
            <div style={{fontSize:10,color:'#64748b',marginTop:2}}>{a.type} · {a.time}</div>
          </div>
        </div>
      ))}
    </div>
  );
}

const CHART_COLORS = { voltage: '#3b82f6', current: '#f59e0b', temperature: '#ef4444', power: '#8b5cf6', stress: '#10b981' };

export default function VoltGuardDashboard() {
  const [data, setData] = useState(() => generateInitialData());
  const [mode, setMode] = useState('normal');
  const [activeChart, setActiveChart] = useState('voltage');
  const [tick, setTick] = useState(0);
  const [healingActions, setHealingActions] = useState([]);
  const [isPaused, setIsPaused] = useState(false);
  const stateRef = useRef({ soc: 0.68, temp: 32, time: 60, phase: 'urban', phaseTimer: 0, warningCount: 0 });

  const cells = useMemo(() => {
    const last = data[data.length - 1];
    if (!last) return Array(12).fill(3.7);
    const base = last.cellV || 3.7;
    return Array.from({length: 12}, (_, i) => base + (Math.sin(i*1.3)*0.012 + (Math.random()-0.5)*0.008));
  }, [data]);

  const latest = data[data.length - 1] || {};
  const health = useMemo(() => Math.max(78, Math.min(98, 95 - tick * 0.008)), [tick]);
  const range = useMemo(() => Math.round((latest.soc || 70) / 100 * 6.5 * 69), [latest.soc]);
  const predTemp = useMemo(() => Math.round(((latest.temperature || 30) + (latest.stress || 0.2) * 8) * 10) / 10, [latest]);
  const rul = useMemo(() => Math.max(800, Math.round(2200 - tick * 0.5 - (latest.stress || 0) * 100)), [tick, latest.stress]);

  useEffect(() => {
    if (isPaused) return;
    const iv = setInterval(() => {
      setTick(t => t + 1);
      const st = stateRef.current;
      st.time += 0.5; st.phaseTimer += 0.5;

      if (st.phase === 'urban' && st.phaseTimer > 30) { st.phase = 'highway'; st.phaseTimer = 0; }
      else if (st.phase === 'highway' && st.phaseTimer > 25) { st.phase = st.soc > 0.15 ? 'urban' : 'charge'; st.phaseTimer = 0; }
      else if (st.phase === 'charge' && st.soc > 0.88) { st.phase = 'urban'; st.phaseTimer = 0; }

      let current;
      if (st.phase === 'highway') current = 55 + 14*Math.sin(st.time*0.12) + (Math.random()-0.5)*8;
      else if (st.phase === 'charge') current = -(2 * (1 - st.soc) * 20 + 5);
      else current = 22 + 20*Math.sin(st.time*0.18) + 15*Math.max(0,Math.sin(st.time*0.3)) + (Math.random()-0.5)*6;

      st.soc -= current * 0.5 / (3600 * 20); st.soc = Math.max(0.05, Math.min(0.98, st.soc));
      const heat = current*current*0.025*96/1200, cool = 0.008*(st.temp-25);
      st.temp += (heat - cool)*0.5 + (Math.random()-0.5)*0.1; st.temp = Math.max(20, Math.min(58, st.temp));

      const cellV = interpOCV(st.soc) - current/4*0.025;
      const packV = cellV * 96;
      const cRate = Math.abs(current)/20;
      const tempStress = 1/(1+Math.exp(-(st.temp-40)/5));
      const crStress = Math.min(1,(cRate/2)**1.5);
      const stress = 0.3*tempStress + 0.3*crStress + 0.2*4*(st.soc-0.5)**2 + 0.2*Math.random()*0.2;

      let newMode = 'normal';
      if (stress > 0.85 || st.temp > 50) newMode = 'emergency';
      else if (stress > 0.6 || st.temp > 42) {
        newMode = 'healing'; st.warningCount++;
        if (st.warningCount % 8 === 1) {
          setHealingActions(prev => [{
            type: st.temp > 42 ? 'power_limit' : 'micro_rest',
            reason: st.temp > 42 ? `Thermal protection: ${st.temp.toFixed(1)}°C → power limited to ${Math.round(100 - (st.temp-40)*4)}%` : `Stress relief: index ${stress.toFixed(2)} → micro-rest applied`,
            priority: st.temp > 42 ? 1 : 3,
            time: `${Math.floor(st.time/60)}:${String(Math.floor(st.time%60)).padStart(2,'0')}`,
          }, ...prev].slice(0, 30));
        }
      } else if (stress > 0.45) newMode = 'warning';

      setMode(newMode);
      const point = { time: Math.round(st.time), timeLabel: `${Math.floor(st.time/60)}:${String(Math.floor(st.time%60)).padStart(2,'0')}`, soc: Math.round(st.soc*1000)/10, voltage: Math.round(packV*10)/10, current: Math.round(current*10)/10, temperature: Math.round(st.temp*10)/10, cellV: Math.round(cellV*1000)/1000, power: Math.round(packV*current/100)/10, stress: Math.round(stress*1000)/1000, phase: st.phase };
      setData(prev => [...prev.slice(-180), point]);
    }, 600);
    return () => clearInterval(iv);
  }, [isPaused]);

  const modeStyle = MODE_STYLES[mode] || MODE_STYLES.normal;
  const chartData = data.slice(-90);
  const chartKey = activeChart === 'power' ? 'power' : activeChart;

  return (
    <div style={{fontFamily:'-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif',color:'#e2e8f0',background:'#020617',minHeight:'100vh',padding:'0'}}>
      {/* ─── Top Bar ─── */}
      <div style={{padding:'12px 20px',display:'flex',alignItems:'center',justifyContent:'space-between',borderBottom:'1px solid #0f172a',background:'#0a0f1c'}}>
        <div style={{display:'flex',alignItems:'center',gap:12}}>
          <div style={{display:'flex',alignItems:'center',gap:6}}>
            <Shield size={18} color="#3b82f6" strokeWidth={2}/>
            <span style={{fontSize:16,fontWeight:600,letterSpacing:-0.3,color:'#f1f5f9'}}>VoltGuard</span>
            <span style={{fontSize:10,color:'#3b82f6',background:'#172554',padding:'2px 6px',borderRadius:4,fontWeight:500}}>BMS v2.1</span>
          </div>
          <div style={{width:1,height:20,background:'#1e293b',margin:'0 4px'}}/>
          <div style={{display:'flex',alignItems:'center',gap:6,padding:'4px 10px',background:'#0f172a',borderRadius:6,border:'1px solid #1e293b'}}>
            <Radio size={12} color="#64748b"/>
            <span style={{fontSize:12,color:'#94a3b8'}}>EV-7200 Pack</span>
            <ChevronDown size={12} color="#64748b"/>
          </div>
        </div>
        <div style={{display:'flex',alignItems:'center',gap:12}}>
          <div style={{display:'flex',alignItems:'center',gap:6,padding:'5px 12px',borderRadius:6,background:modeStyle.bg,border:`1px solid ${modeStyle.border}`}}>
            <div style={{width:7,height:7,borderRadius:'50%',background:modeStyle.text,boxShadow:`0 0 8px ${modeStyle.text}60`,animation: mode !== 'normal' ? 'pulse 1.5s infinite' : 'none'}}/>
            <span style={{fontSize:12,fontWeight:500,color:modeStyle.text}}>{modeStyle.label}</span>
          </div>
          <button onClick={() => setIsPaused(p => !p)} style={{padding:'5px 10px',background:'#0f172a',border:'1px solid #1e293b',borderRadius:6,color:'#94a3b8',fontSize:11,cursor:'pointer',display:'flex',alignItems:'center',gap:4}}>
            {isPaused ? <Activity size={12}/> : <span style={{width:8,height:8,border:'2px solid #94a3b8',borderRadius:2}}/>}
            {isPaused ? 'Resume' : 'Pause'}
          </button>
        </div>
      </div>

      <style>{`@keyframes pulse{0%,100%{opacity:1}50%{opacity:0.5}}`}</style>

      <div style={{padding:'16px 20px',display:'grid',gridTemplateColumns:'220px 1fr 280px',gap:16,minHeight:0}}>
        {/* ─── Left Column ─── */}
        <div style={{display:'flex',flexDirection:'column',gap:12}}>
          <div style={{background:'#0f172a',borderRadius:12,border:'1px solid #1e293b',padding:'16px 12px',textAlign:'center'}}>
            <SocGauge value={latest.soc || 70} health={Math.round(health)}/>
            <div style={{display:'flex',justifyContent:'center',gap:16,marginTop:8}}>
              <div><div style={{fontSize:10,color:'#64748b'}}>Range</div><div style={{fontSize:15,fontWeight:500,fontVariantNumeric:'tabular-nums'}}>{range} km</div></div>
              <div style={{width:1,background:'#1e293b'}}/>
              <div><div style={{fontSize:10,color:'#64748b'}}>Energy</div><div style={{fontSize:15,fontWeight:500,fontVariantNumeric:'tabular-nums'}}>{Math.round(latest.soc/100*69*10)/10} kWh</div></div>
            </div>
          </div>

          <div style={{display:'flex',flexDirection:'column',gap:6}}>
            <MetricCard icon={Thermometer} label="Pack temp" value={latest.temperature || 30} unit="°C" color={latest.temperature > 40 ? '#ef4444' : '#3b82f6'} small/>
            <MetricCard icon={Zap} label="Power" value={Math.abs(latest.power || 0)} unit="kW" color="#f59e0b" small/>
            <MetricCard icon={Activity} label="Current" value={latest.current || 0} unit="A" color="#8b5cf6" small/>
            <MetricCard icon={Gauge} label="Pack V" value={latest.voltage || 350} unit="V" color="#10b981" small/>
          </div>

          <div style={{background:'#0f172a',borderRadius:10,border:'1px solid #1e293b',padding:'12px'}}>
            <div style={{fontSize:11,color:'#64748b',marginBottom:8,letterSpacing:0.3,textTransform:'uppercase',display:'flex',alignItems:'center',gap:5}}>
              <Cpu size={12}/> Cell voltages
            </div>
            <CellGrid cells={cells}/>
          </div>
        </div>

        {/* ─── Center Column ─── */}
        <div style={{display:'flex',flexDirection:'column',gap:12}}>
          {/* Chart tabs */}
          <div style={{background:'#0f172a',borderRadius:12,border:'1px solid #1e293b',overflow:'hidden'}}>
            <div style={{display:'flex',borderBottom:'1px solid #1e293b'}}>
              {[{k:'voltage',l:'Voltage'},{k:'current',l:'Current'},{k:'temperature',l:'Temperature'},{k:'power',l:'Power'},{k:'stress',l:'Stress'}].map(({k,l}) => (
                <button key={k} onClick={() => setActiveChart(k)} style={{flex:1,padding:'10px 8px',fontSize:12,fontWeight:activeChart===k?500:400,color:activeChart===k?CHART_COLORS[k]:'#64748b',background:activeChart===k?'#0a0f1c':'transparent',border:'none',borderBottom:activeChart===k?`2px solid ${CHART_COLORS[k]}`:'2px solid transparent',cursor:'pointer',transition:'all 0.15s'}}>
                  {l}
                </button>
              ))}
            </div>
            <div style={{padding:'12px 8px 4px'}}>
              <ResponsiveContainer width="100%" height={220}>
                <AreaChart data={chartData} margin={{top:5,right:10,left:-15,bottom:0}}>
                  <defs>
                    <linearGradient id={`grad-${chartKey}`} x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor={CHART_COLORS[chartKey]} stopOpacity={0.25}/>
                      <stop offset="95%" stopColor={CHART_COLORS[chartKey]} stopOpacity={0}/>
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false}/>
                  <XAxis dataKey="timeLabel" tick={{fontSize:10,fill:'#475569'}} tickLine={false} axisLine={{stroke:'#1e293b'}} interval={14}/>
                  <YAxis tick={{fontSize:10,fill:'#475569'}} tickLine={false} axisLine={false} domain={chartKey==='stress'?[0,1]:'auto'}/>
                  <Tooltip contentStyle={{background:'#1e293b',border:'1px solid #334155',borderRadius:8,fontSize:12}} labelStyle={{color:'#94a3b8'}} itemStyle={{color:CHART_COLORS[chartKey]}}/>
                  {chartKey === 'temperature' && <ReferenceLine y={40} stroke="#ef444480" strokeDasharray="5 5" label={{value:'Warning',fill:'#ef4444',fontSize:10,position:'right'}}/>}
                  {chartKey === 'stress' && <ReferenceLine y={0.6} stroke="#f59e0b80" strokeDasharray="5 5"/>}
                  <Area type="monotone" dataKey={chartKey} stroke={CHART_COLORS[chartKey]} fill={`url(#grad-${chartKey})`} strokeWidth={1.8} dot={false} animationDuration={300}/>
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* SoC & Temp dual chart */}
          <div style={{background:'#0f172a',borderRadius:12,border:'1px solid #1e293b',padding:'12px 8px 4px'}}>
            <div style={{fontSize:11,color:'#64748b',padding:'0 8px 8px',letterSpacing:0.3,textTransform:'uppercase'}}>SoC & thermal trend</div>
            <ResponsiveContainer width="100%" height={150}>
              <LineChart data={chartData} margin={{top:5,right:10,left:-15,bottom:0}}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false}/>
                <XAxis dataKey="timeLabel" tick={{fontSize:10,fill:'#475569'}} tickLine={false} axisLine={{stroke:'#1e293b'}} interval={14}/>
                <YAxis yAxisId="soc" tick={{fontSize:10,fill:'#475569'}} tickLine={false} axisLine={false} domain={[0,100]}/>
                <YAxis yAxisId="temp" orientation="right" tick={{fontSize:10,fill:'#475569'}} tickLine={false} axisLine={false}/>
                <Tooltip contentStyle={{background:'#1e293b',border:'1px solid #334155',borderRadius:8,fontSize:12}} labelStyle={{color:'#94a3b8'}}/>
                <Line yAxisId="soc" type="monotone" dataKey="soc" stroke="#10b981" strokeWidth={1.5} dot={false} name="SoC %"/>
                <Line yAxisId="temp" type="monotone" dataKey="temperature" stroke="#ef4444" strokeWidth={1.5} dot={false} name="Temp °C"/>
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* ─── Right Column ─── */}
        <div style={{display:'flex',flexDirection:'column',gap:12}}>
          {/* Prediction Panel */}
          <div style={{background:'#0f172a',borderRadius:12,border:'1px solid #1e293b',padding:14}}>
            <div style={{fontSize:11,color:'#64748b',marginBottom:12,letterSpacing:0.3,textTransform:'uppercase',display:'flex',alignItems:'center',gap:5}}>
              <TrendingUp size={12}/> ML predictions
            </div>
            <div style={{display:'flex',flexDirection:'column',gap:10}}>
              <div>
                <div style={{display:'flex',justifyContent:'space-between',alignItems:'center',marginBottom:4}}>
                  <span style={{fontSize:12,color:'#94a3b8'}}>Stress index</span>
                  <span style={{fontSize:14,fontWeight:500,fontVariantNumeric:'tabular-nums',color: latest.stress > 0.6 ? '#f59e0b' : latest.stress > 0.85 ? '#ef4444' : '#10b981'}}>{((latest.stress || 0)*100).toFixed(1)}%</span>
                </div>
                <div style={{height:6,background:'#1e293b',borderRadius:3,overflow:'hidden'}}>
                  <div style={{height:'100%',width:`${Math.min(100,(latest.stress||0)*100)}%`,background: latest.stress > 0.6 ? (latest.stress > 0.85 ? '#ef4444' : '#f59e0b') : '#10b981',borderRadius:3,transition:'width 0.3s'}}/>
                </div>
              </div>
              <div style={{display:'grid',gridTemplateColumns:'1fr 1fr',gap:8}}>
                <div style={{padding:10,background:'#0a0f1c',borderRadius:8}}>
                  <div style={{fontSize:10,color:'#64748b',marginBottom:3}}>Temp +60s</div>
                  <div style={{fontSize:16,fontWeight:500,fontVariantNumeric:'tabular-nums',color: predTemp > 42 ? '#f59e0b' : '#e2e8f0'}}>{predTemp}°C</div>
                </div>
                <div style={{padding:10,background:'#0a0f1c',borderRadius:8}}>
                  <div style={{fontSize:10,color:'#64748b',marginBottom:3}}>RUL est.</div>
                  <div style={{fontSize:16,fontWeight:500,fontVariantNumeric:'tabular-nums'}}>{rul.toLocaleString()}</div>
                  <div style={{fontSize:9,color:'#64748b'}}>cycles</div>
                </div>
              </div>
              <div style={{padding:10,background:'#0a0f1c',borderRadius:8}}>
                <div style={{fontSize:10,color:'#64748b',marginBottom:3}}>Battery health (SoH)</div>
                <div style={{display:'flex',alignItems:'baseline',gap:4}}>
                  <span style={{fontSize:20,fontWeight:500,color:'#10b981',fontVariantNumeric:'tabular-nums'}}>{Math.round(health)}</span>
                  <span style={{fontSize:12,color:'#64748b'}}>%</span>
                </div>
                <div style={{height:4,background:'#1e293b',borderRadius:2,marginTop:6}}>
                  <div style={{height:'100%',width:`${health}%`,background:'#10b981',borderRadius:2}}/>
                </div>
              </div>
            </div>
          </div>

          {/* EKF Panel */}
          <div style={{background:'#0f172a',borderRadius:12,border:'1px solid #1e293b',padding:14}}>
            <div style={{fontSize:11,color:'#64748b',marginBottom:10,letterSpacing:0.3,textTransform:'uppercase',display:'flex',alignItems:'center',gap:5}}>
              <Waves size={12}/> EKF estimation
            </div>
            <div style={{display:'grid',gridTemplateColumns:'1fr 1fr',gap:8}}>
              {[
                {l:'OCV',v:`${interpOCV((latest.soc||70)/100).toFixed(2)} V`},
                {l:'IR drop',v:`${((latest.current||0)/4*0.025).toFixed(3)} V`},
                {l:'Confidence',v:'96.2%'},
                {l:'Innovation',v:`${(Math.random()*0.004-0.002).toFixed(4)} V`},
              ].map(({l,v}) => (
                <div key={l} style={{padding:'6px 8px'}}>
                  <div style={{fontSize:10,color:'#475569'}}>{l}</div>
                  <div style={{fontSize:13,fontWeight:500,fontVariantNumeric:'tabular-nums',color:'#cbd5e1'}}>{v}</div>
                </div>
              ))}
            </div>
          </div>

          {/* Self-healing Log */}
          <div style={{background:'#0f172a',borderRadius:12,border:'1px solid #1e293b',overflow:'hidden',flex:1}}>
            <div style={{padding:'12px 14px',borderBottom:'1px solid #1e293b',display:'flex',alignItems:'center',justifyContent:'space-between'}}>
              <div style={{fontSize:11,color:'#64748b',letterSpacing:0.3,textTransform:'uppercase',display:'flex',alignItems:'center',gap:5}}>
                <Heart size={12}/> Healing actions
              </div>
              <span style={{fontSize:10,color:'#475569',background:'#0a0f1c',padding:'2px 6px',borderRadius:4}}>{healingActions.length}</span>
            </div>
            <HealingLog actions={healingActions}/>
          </div>

          {/* Drive Mode */}
          <div style={{background:'#0f172a',borderRadius:10,border:'1px solid #1e293b',padding:'10px 14px',display:'flex',justifyContent:'space-between',alignItems:'center'}}>
            <div>
              <div style={{fontSize:10,color:'#475569',textTransform:'uppercase',letterSpacing:0.3}}>Drive cycle</div>
              <div style={{fontSize:14,fontWeight:500,color:'#e2e8f0',textTransform:'capitalize',marginTop:2}}>{latest.phase || 'Urban'}</div>
            </div>
            <div style={{padding:'4px 10px',background: latest.phase === 'highway' ? '#172554' : latest.phase === 'charge' ? '#052e16' : '#1c1917',borderRadius:6,fontSize:11,color: latest.phase === 'highway' ? '#60a5fa' : latest.phase === 'charge' ? '#4ade80' : '#a8a29e'}}>
              {latest.phase === 'charge' ? 'Regen/Charging' : latest.phase === 'highway' ? 'High load' : 'Mixed load'}
            </div>
          </div>
        </div>
      </div>

      {/* ─── Bottom Status ─── */}
      <div style={{padding:'8px 20px',borderTop:'1px solid #0f172a',display:'flex',justifyContent:'space-between',alignItems:'center',fontSize:10,color:'#475569'}}>
        <div style={{display:'flex',gap:16}}>
          <span>Pack: 96s4p NMC</span>
          <span>Nominal: 69 kWh / 345.6V</span>
          <span>Firmware: v2.1.4-rc3</span>
        </div>
        <div style={{display:'flex',gap:12,alignItems:'center'}}>
          <span style={{display:'flex',alignItems:'center',gap:4}}><div style={{width:5,height:5,borderRadius:'50%',background:'#10b981'}}/>EKF active</span>
          <span style={{display:'flex',alignItems:'center',gap:4}}><div style={{width:5,height:5,borderRadius:'50%',background:'#3b82f6'}}/>ML online</span>
          <span>Uptime: {Math.floor(tick*0.6/60)}h {Math.round(tick*0.6%60)}m</span>
        </div>
      </div>
    </div>
  );
}
