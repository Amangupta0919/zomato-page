import React, { useEffect, useState } from 'react'; import { createRoot } from 'react-dom/client'; import axios from 'axios'; import { Activity, AlertTriangle, ArrowUpRight, Bot, CheckCircle2, Clock3, LayoutDashboard, Menu, Send, ShieldCheck, Sparkles, Utensils, X, Zap } from 'lucide-react'; import './styles.css';
const API = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000', api = axios.create({ baseURL: API, timeout: 30000 });
const sample = { customer_id: 1, restaurant_id: 1, order_ts: '2026-02-01 19:00', city: 'Pune', items: 2, order_value_inr: 450, distance_km: 5, prep_time_min: 18, rider_load: 2, weather: 'Clear', payment_mode: 'upi', promo_used: 0 };
function App() { const [page, P] = useState('Overview'), [health, H] = useState('Checking'), [info, I] = useState(null), [mobile, M] = useState(false), [toast, T] = useState(''); useEffect(() => { api.get('/health').then(() => H('Online')).catch(() => H('Offline')); api.get('/info').then(r => I(r.data)).catch(() => { }); }, []); const notify = s => { T(s); setTimeout(() => T(''), 3000) }; const nav = [['Overview', LayoutDashboard], ['ETA prediction', Clock3], ['Cancellation risk', AlertTriangle], ['AI support', Bot]]; return <div className="shell"><aside className={mobile ? 'sidebar open' : 'sidebar'}><div className="brand"><span><Utensils /></span><div><b>zomato</b><small>ORDER INTELLIGENCE</small></div><button className="close" onClick={() => M(false)}><X /></button></div><label>WORKSPACE</label>{nav.map(([n, Icon]) => <button key={n} className={'nav ' + (page === n ? 'selected' : '')} onClick={() => { P(n); M(false) }}><Icon size={18} />{n}</button>)}<div className="sidefoot"><ShieldCheck /><b>Responsible AI</b><p>Predictions support decisions. Review the context before taking action.</p><a href={API + '/docs'} target="_blank">API documentation ↗</a></div></aside>{mobile && <div className="shade" onClick={() => M(false)} />}<main><header><button className="hamb" onClick={() => M(true)}><Menu /></button><span>Workspace&nbsp; / &nbsp;<b>{page}</b></span><div className={'status ' + (health === 'Online' ? 'good' : '')}>● {health === 'Online' ? 'API connected' : health === 'Offline' ? 'API disconnected' : 'Connecting'}</div></header><section className="content">{page === 'Overview' ? <><div className="heading"><div><small>YOUR WORKSPACE</small><h1>Order intelligence,<br />at a glance.</h1><p>One workspace for delivery predictions, cancellation signals and customer support.</p></div><div className="spark"><Sparkles size={28} /></div></div><div className="hero"><div><small><Zap size={13} /> INTELLIGENCE PLATFORM</small><h2>Make every order<br />a smarter decision.</h2><p>Use machine learning to understand delivery performance and support customers with confidence.</p></div><div className="hero-art"><div><Utensils size={42} /></div><span>ETA insights</span><i>Risk signals</i></div></div><div className="section"><div><h2>Platform health</h2><p>Live connection to your local FastAPI service</p></div><a href={API + '/docs'} target="_blank">View API docs ↗</a></div><div className="healthgrid"><article><small>API SERVICE</small><h3><i className={health === 'Online' ? 'dot' : 'dot off'} />{health}</h3><p>{health === 'Online' ? 'Backend is responding' : 'Start FastAPI on port 8000'}</p></article><article><small>ETA MODEL</small><h3>{info?.eta_model || 'Awaiting API'}</h3><p>Delivery-time estimation pipeline</p></article><article><small>CANCELLATION MODEL</small><h3>{info?.cancel_model || 'Awaiting API'}</h3><p>Order cancellation classifier</p></article></div><div className="section"><div><h2>Intelligence modules</h2><p>Select a tool to analyse an order</p></div></div><div className="modules">{[['ETA prediction', 'Estimate delivery time from order and delivery conditions.', Clock3, 'red'], ['Cancellation risk', 'Estimate cancellation probability and flag higher-risk orders.', AlertTriangle, 'amber'], ['AI support', 'Ask questions and get support responses from the help centre.', Bot, 'purple']].map(([n, d, Icon, c]) => <button className="module" onClick={() => P(n)} key={n}><span className={c}><Icon /></span><small>INTELLIGENCE MODULE</small><h3>{n}</h3><p>{d}</p><b>Open module ↗</b></button>)}</div></> : page === 'ETA prediction' || page === 'Cancellation risk' ? <Predict kind={page} notify={notify} /> : <Support />}<footer>© 2026 Order Intelligence Platform <span>Predictive food-delivery operations</span></footer></section></main>{toast && <div className="toast"><CheckCircle2 size={17} />{toast}</div>}</div> }
function Heading({ eyebrow, title, desc, Icon }) { return <div className="pagehead"><div><small>{eyebrow}</small><h1>{title}</h1><p>{desc}</p></div><span><Icon /></span></div> }
function Predict({ kind, notify }) {
    const [v, V] = useState(sample), [result, R] = useState(null), [busy, B] = useState(false), [error, E] = useState(''); const set = (k, x) => V(p => ({ ...p, [k]: x }));

    const run = async e => {
        e.preventDefault();

        B(true);
        R(null);
        E('');

        try {
            // Generate a new customer ID for this synthetic order
            const customerId = Math.floor(
                100000 + Math.random() * 900000
            );

            // Prepare data for FastAPI
            const orderData = {
                ...v,
                customer_id: customerId,
                weather: v.weather.toLowerCase(),
                payment_mode: v.payment_mode.toLowerCase()
            };

            console.log("Sending order to backend:", orderData);

            // Send data to backend
            const r = await api.post(
                kind === 'ETA prediction'
                    ? '/predict/eta'
                    : '/predict/cancel-risk',
                orderData
            );

            console.log("Backend response:", r.data);

            R({
                ...r.data,
                customer_id: customerId
            });

            notify(`Prediction generated. Customer ID: ${customerId}`);

        } catch (err) {
            console.error("Prediction error:", err);

            E(
                err.response?.data?.detail ||
                'API connection failed. Check that FastAPI is running on port 8000.'
            );

        } finally {
            B(false);
        }
    };

    const fields = [['Order value (₹)', 'order_value_inr'], ['Distance (km)', 'distance_km'], ['Number of items', 'items'], ['Preparation time (min)', 'prep_time_min'], ['Rider load', 'rider_load'], ['City', 'city', 'text']]; return <><Heading eyebrow="PREDICTIVE MODELLING / PART B" title={kind} desc={kind === 'ETA prediction' ? 'Estimate how long an order may take based on distance, preparation time and delivery conditions.' : 'Estimate the probability that an order may be cancelled.'} Icon={kind === 'ETA prediction' ? Clock3 : AlertTriangle} /><div className="twocol"><form className="panel" onSubmit={run}><h3>Order details</h3><p>Enter the conditions for this order.</p><div className="fields">{fields.map(([label, k, t]) => <label key={k}>{label}<input type={t || 'number'} step={k === 'distance_km' || k === 'order_value_inr' ? '0.1' : '1'} value={v[k]} onChange={e => set(k, t ? e.target.value : Number(e.target.value))} required /></label>)}<label>Weather
        <select
            value={v.weather}
            onChange={e => set('weather', e.target.value)}
        >
            <option value="clear">Clear</option>
            <option value="rain">Rain</option>
            <option value="heavy_rain">Heavy Rain</option>
        </select>
    </label><label>Payment mode<select value={v.payment_mode} onChange={e => set('payment_mode', e.target.value)}><option value="upi">UPI</option><option value="card">Card</option><option value="cash">Cash</option><option value="wallet">Wallet</option></select></label></div><button className="primary" disabled={busy}>{busy ? 'Analysing…' : kind === 'ETA prediction' ? 'Predict delivery time' : 'Analyse cancellation risk'} <ArrowUpRight size={16} /></button></form><div className="panel output"><small>MODEL OUTPUT</small>{result ? (kind === 'ETA prediction' ? <><p>Estimated delivery time</p><strong>{Number(result.eta_minutes).toFixed(1)} <em>minutes</em></strong><div className="success"><CheckCircle2 size={15} /> Prediction completed</div></> : <><p>Cancellation probability</p><strong>{(result.cancel_probability * 100).toFixed(1)}<em>%</em></strong><div className={result.flag ? 'risk' : 'success'}>{result.flag ? '⚠ Above decision threshold' : '✓ Below decision threshold'}</div><div className="meta">Decision threshold <b>{(result.threshold * 100).toFixed(1)}%</b></div></>) : <div className="placeholder"><span>{kind === 'ETA prediction' ? <Clock3 /> : <ShieldCheck />}</span><b>Your result will appear here</b><p>Complete the order details and run the model to see its output.</p></div>}{error && <div className="error">{error}</div>}</div></div><div className="tip"><Activity size={18} /><div><b>How it works</b><p>The saved machine-learning pipeline processes the order features and returns a prediction. Treat it as decision support, not a guarantee.</p></div></div></>
}
function Support() { const [q, Q] = useState(''), [msgs, S] = useState([{ role: 'bot', text: 'Hello! I’m your Order Intelligence support assistant. Ask me about delivery, cancellations or help-centre policies.' }]), [busy, B] = useState(false); const send = async e => { e.preventDefault(); let text = q.trim(); if (!text || busy) return; S(m => [...m, { role: 'user', text }]); Q(''); B(true); try { let r = await api.post('/support/ask', { question: text }); S(m => [...m, { role: 'bot', text: r.data.answer, refused: r.data.refused }]) } catch { S(m => [...m, { role: 'bot', text: 'I could not connect to the support service. Please check the API.' }]) } finally { B(false) } }; return <><Heading eyebrow="CUSTOMER EXPERIENCE / PART D" title="AI support assistant" desc="A conversational support experience with retrieval and safety checks." Icon={Bot} /><div className="chat"><div className="chathead"><span><Bot /></span><div><b>Order Support AI</b><small>● Assistant available</small></div><label>AI ASSISTANT</label></div><div className="messages">{msgs.map((m, i) => <div className={'msg ' + m.role} key={i}><span>{m.role === 'bot' ? <Bot size={15} /> : 'YOU'}</span><p>{m.text}{m.refused && <small className="refused">Guardrail refusal</small>}</p></div>)}{busy && <div className="msg bot"><span><Bot size={15} /></span><p>Thinking…</p></div>}</div><form className="compose" onSubmit={send}><input value={q} onChange={e => Q(e.target.value)} placeholder="Ask about an order or delivery policy…" /><button disabled={!q.trim() || busy}><Send size={17} /></button></form></div><div className="tip"><ShieldCheck size={18} /><div><b>Safety checks enabled</b><p>Input and output guardrails help keep support interactions within safe boundaries.</p></div></div></> }
createRoot(document.getElementById('root')).render(<App />);
