import { useCallback, useEffect, useRef, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import "./App.css";

const API_BASE = import.meta.env.VITE_API_BASE ?? "http://localhost:8000";
const CAP_MIN = 0.05;
const CAP_MAX = 0.4;
const DEBOUNCE_MS = 150;

const pct = (val) => `${(val * 100).toFixed(1)}%`;
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const fmtThreshold = (val) => {
  const s = Number(val).toFixed(4).replace(/0+$/, "");
  const parts = s.split(".");
  const dec = parts[1] ?? "";
  return `${parts[0]}.${dec.padEnd(2, "0")}`;
};

function useDebounced(value, delay = DEBOUNCE_MS) {
  const [debounced, setDebounced] = useState(value);
  useEffect(() => {
    const id = setTimeout(() => setDebounced(value), delay);
    return () => clearTimeout(id);
  }, [value, delay]);
  return debounced;
}

async function getJson(path, options) {
  const res = await fetch(`${API_BASE}${path}`, options);
  if (!res.ok) {
    let detail = "";
    try {
      const body = await res.json();
      if (typeof body.detail === "string") detail = body.detail;
    } catch {
      // response had no JSON body
    }
    throw new Error(detail || `Request failed (${res.status})`);
  }
  return res.json();
}

export default function App() {
  const [overview, setOverview] = useState(null);
  const [evalData, setEvalData] = useState(null);
  const [compareData, setCompareData] = useState(null);
  const [errors, setErrors] = useState({});

  const [threshold, setThreshold] = useState(0.5);
  const [capacityRate, setCapacityRate] = useState(0.15);
  // Text draft for the capacity number box so multi-digit values can be typed;
  // it is committed (clamped) on blur or Enter.
  const [capacityText, setCapacityText] = useState("15");
  const [cmpA, setCmpA] = useState(0.37);
  const [cmpB, setCmpB] = useState(0.5);

  // Only seed Threshold A from the backend once; later capacity changes must
  // not overwrite what the analyst typed.
  const cmpSeeded = useRef(false);

  // Sliders update instantly; requests fire after the user pauses.
  const dThreshold = useDebounced(threshold);
  const dCapacity = useDebounced(capacityRate);
  const dCmpA = useDebounced(cmpA);
  const dCmpB = useDebounced(cmpB);

  const setError = useCallback((key, message) => {
    setErrors((prev) => (prev[key] === message ? prev : { ...prev, [key]: message }));
  }, []);

  const commitCapacity = () => {
    const v = clamp((Number(capacityText) || 15) / 100, CAP_MIN, CAP_MAX);
    setCapacityRate(v);
    setCapacityText(String(Math.round(v * 100)));
  };

  useEffect(() => {
    const ctrl = new AbortController();
    getJson(`/api/overview?capacity_rate=${dCapacity}`, { signal: ctrl.signal })
      .then((data) => {
        setOverview(data);
        if (!cmpSeeded.current) {
          setCmpA(data.recommended.threshold);
          cmpSeeded.current = true;
        }
        setError("overview", "");
      })
      .catch((err) => {
        if (err.name !== "AbortError") setError("overview", err.message);
      });
    return () => ctrl.abort();
  }, [dCapacity, setError]);

  useEffect(() => {
    const ctrl = new AbortController();
    getJson(`/api/evaluate?threshold=${dThreshold}&capacity_rate=${dCapacity}`, {
      signal: ctrl.signal,
    })
      .then((data) => {
        setEvalData(data);
        setError("evaluate", "");
      })
      .catch((err) => {
        if (err.name !== "AbortError") setError("evaluate", err.message);
      });
    return () => ctrl.abort();
  }, [dThreshold, dCapacity, setError]);

  useEffect(() => {
    const ctrl = new AbortController();
    getJson("/api/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ thresholds: [dCmpA, dCmpB], capacity_rate: dCapacity }),
      signal: ctrl.signal,
    })
      .then((data) => {
        setCompareData(data);
        setError("compare", "");
      })
      .catch((err) => {
        if (err.name !== "AbortError") setError("compare", err.message);
      });
    return () => ctrl.abort();
  }, [dCmpA, dCmpB, dCapacity, setError]);

  const errorMessages = [...new Set(Object.values(errors).filter(Boolean))];
  const errorBanner =
    errorMessages.length > 0 ? (
      <div className="error-banner" role="alert">
        {errorMessages.map((m) => (
          <div key={m}>{m}</div>
        ))}
        <div>
          Check that FastAPI is running on <code>{API_BASE}</code>. Showing the last
          successful results where available.
        </div>
      </div>
    ) : null;

  if (!overview || !evalData) {
    return (
      <div className="app-shell">
        {errorBanner}
        {!errorBanner && <div>Loading holdout scores...</div>}
      </div>
    );
  }

  const cur = evalData.current;
  const rec = evalData.recommended;
  const topFeatures = overview.feature_importance.slice(0, 10).map((f) => ({
    ...f,
    signed: f.coefficient,
  }));

  const rowA = compareData?.comparisons?.[0];
  const rowB = compareData?.comparisons?.[1];

  return (
    <div className="app-shell">
      {errorBanner}

      <header className="header">
        <div>
          <div className="eyebrow">Model Validation Workbench</div>
          <h1>Credit Card Risk Threshold Lab</h1>
          <p className="subtitle">
            Cutoffs are chosen on a validation split and reported on an untouched 20%
            stratified holdout
          </p>
        </div>
        <div className="meta-strip">
          <div className="meta-item">
            <span className="meta-label">Holdout Accounts</span>
            <span className="meta-val">{overview.holdout_size.toLocaleString()}</span>
          </div>
          <div className="meta-item">
            <span className="meta-label">Default Rate</span>
            <span className="meta-val">{pct(overview.holdout_default_rate)}</span>
          </div>
          <div className="meta-item">
            <span className="meta-label">ROC-AUC</span>
            <span className="meta-val">{overview.roc_auc}</span>
          </div>
          <div className="meta-item">
            <span className="meta-label">PR-AUC</span>
            <span className="meta-val">{overview.pr_auc}</span>
          </div>
        </div>
      </header>

      <section className="panel controls-grid">
        <div className="control-block">
          <label htmlFor="threshold-slider">
            <span>Decision Threshold (τ)</span>
            <span className={`status-tag ${cur.within_capacity ? "tag-ok" : "tag-over"}`}>
              {cur.within_capacity ? "WITHIN CAPACITY" : "EXCEEDS CAPACITY"} ·{" "}
              {pct(cur.capacity_utilization)}
            </span>
          </label>
          <div className="slider-row">
            <input
              id="threshold-slider"
              type="range"
              min="0.05"
              max="0.95"
              step="0.01"
              value={threshold}
              onChange={(e) => setThreshold(Number(e.target.value))}
            />
            <input
              className="num-input"
              aria-label="Decision threshold value"
              type="number"
              min="0"
              max="1"
              step="0.01"
              value={threshold}
              onChange={(e) => setThreshold(clamp(Number(e.target.value) || 0, 0, 1))}
            />
          </div>
          <div className="preset-row">
            <button className="btn btn-primary" onClick={() => setThreshold(rec.threshold)}>
              Use Validation Cutoff ({fmtThreshold(rec.threshold)})
            </button>
            <button className="btn" onClick={() => setThreshold(0.5)}>
              Set Standard (0.50)
            </button>
            <button className="btn" onClick={() => setThreshold(0.25)}>
              Set Aggressive (0.25)
            </button>
          </div>
        </div>

        <div className="control-block">
          <label htmlFor="capacity-slider">
            <span>Manual Review Capacity (% of Holdout)</span>
            <span className="mono" style={{ fontSize: "0.82rem", color: "#4b5563" }}>
              Limit: {cur.max_review_capacity.toLocaleString()} accounts
            </span>
          </label>
          <div className="slider-row">
            <input
              id="capacity-slider"
              type="range"
              min={CAP_MIN}
              max={CAP_MAX}
              step="0.01"
              value={capacityRate}
              onChange={(e) => {
                const v = Number(e.target.value);
                setCapacityRate(v);
                setCapacityText(String(Math.round(v * 100)));
              }}
            />
            <input
              className="num-input"
              aria-label="Review capacity percent"
              type="number"
              min={CAP_MIN * 100}
              max={CAP_MAX * 100}
              step="1"
              value={capacityText}
              onChange={(e) => setCapacityText(e.target.value)}
              onBlur={commitCapacity}
              onKeyDown={(e) => e.key === "Enter" && commitCapacity()}
            />
          </div>
          <p className="chart-caption">
            Cutoff chosen on validation for a {pct(capacityRate)} cap:{" "}
            <strong className="mono">τ = {fmtThreshold(rec.threshold)}</strong>. On holdout it
            reviews {rec.review_count.toLocaleString()} accounts ({pct(rec.review_rate)}) and
            catches {rec.correct_flags} / {rec.observed_defaults} defaults
            {rec.within_capacity
              ? "."
              : " (slightly over the cap: holdout volume drifts from validation)."}
          </p>
        </div>
      </section>

      <section className="kpi-grid">
        <div className="kpi-card kpi-review">
          <div className="kpi-label">Review Volume (TP + FP)</div>
          <div className="kpi-value">{cur.review_count.toLocaleString()}</div>
          <div className="kpi-sub">
            {pct(cur.review_rate)} of holdout · Cap {cur.max_review_capacity.toLocaleString()}
          </div>
        </div>

        <div className="kpi-card kpi-tp">
          <div className="kpi-label">Correct Flags / Caught (TP)</div>
          <div className="kpi-value" style={{ color: "#15803d" }}>
            {cur.correct_flags.toLocaleString()}
          </div>
          <div className="kpi-sub">Recall (capture rate): {pct(cur.recall)}</div>
        </div>

        <div className="kpi-card kpi-fp">
          <div className="kpi-label">False Flags (FP)</div>
          <div className="kpi-value" style={{ color: "#b45309" }}>
            {cur.false_flags.toLocaleString()}
          </div>
          <div className="kpi-sub">
            Precision: {pct(cur.precision)} · Lift: {cur.lift.toFixed(2)}x · FPR:{" "}
            {pct(cur.false_positive_rate)}
          </div>
        </div>

        <div className="kpi-card kpi-fn">
          <div className="kpi-label">Missed Defaults (FN)</div>
          <div className="kpi-value" style={{ color: "#be123c" }}>
            {cur.missed_defaults.toLocaleString()}
          </div>
          <div className="kpi-sub">
            Out of {cur.observed_defaults.toLocaleString()} observed defaults
          </div>
        </div>
      </section>

      <section className="panel">
        <div className="section-head">
          <div className="section-title">
            Side-by-Side Threshold Comparison ({pct(dCapacity)} Review Capacity)
          </div>
          <div className="compare-inputs">
            <label htmlFor="cmp-a">Threshold A:</label>
            <input
              id="cmp-a"
              className="num-input"
              type="number"
              min="0"
              max="1"
              step="0.01"
              value={cmpA}
              onChange={(e) => setCmpA(clamp(Number(e.target.value) || 0, 0, 1))}
            />
            <label htmlFor="cmp-b">Threshold B:</label>
            <input
              id="cmp-b"
              className="num-input"
              type="number"
              min="0"
              max="1"
              step="0.01"
              value={cmpB}
              onChange={(e) => setCmpB(clamp(Number(e.target.value) || 0, 0, 1))}
            />
            <button
              className="btn"
              onClick={() => {
                setCmpA(rec.threshold);
                setCmpB(0.5);
              }}
            >
              Reset (Val Cutoff vs 0.50)
            </button>
          </div>
        </div>

        {rowA && rowB && (
          <>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Threshold (τ)</th>
                    <th>Review Volume</th>
                    <th>Capacity</th>
                    <th>Caught (TP)</th>
                    <th>False Flags (FP)</th>
                    <th>Missed (FN)</th>
                    <th>Precision</th>
                    <th>Recall</th>
                  </tr>
                </thead>
                <tbody>
                  {[rowA, rowB].map((row, idx) => (
                    <tr key={idx}>
                      <td className="mono">
                        <strong>{fmtThreshold(row.threshold)}</strong>
                      </td>
                      <td className="mono">
                        {row.review_count.toLocaleString()} ({pct(row.review_rate)})
                      </td>
                      <td>
                        <span className={`status-tag ${row.within_capacity ? "tag-ok" : "tag-over"}`}>
                          {row.within_capacity ? "Within Cap" : "Over Cap"}
                        </span>
                      </td>
                      <td className="mono" style={{ color: "#15803d", fontWeight: 700 }}>
                        {row.correct_flags.toLocaleString()}
                      </td>
                      <td className="mono" style={{ color: "#b45309" }}>
                        {row.false_flags.toLocaleString()}
                      </td>
                      <td className="mono" style={{ color: "#be123c" }}>
                        {row.missed_defaults.toLocaleString()}
                      </td>
                      <td className="mono">{pct(row.precision)}</td>
                      <td className="mono">{pct(row.recall)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="note-box">
              <strong>Validation Note:</strong> {compareData.justification.text} The
              capacity-optimal cutoff, chosen on the validation split, is{" "}
              <strong className="mono">τ = {fmtThreshold(rec.threshold)}</strong>; on the holdout
              it catches {rec.correct_flags.toLocaleString()} of{" "}
              {rec.observed_defaults.toLocaleString()} defaults ({pct(rec.recall)} recall).
            </div>
          </>
        )}
      </section>

      <section className="charts-grid">
        <div className="panel">
          <div className="section-head">
            <div className="section-title">Holdout Volume &amp; Outcome Curve vs. Threshold</div>
          </div>
          <ResponsiveContainer width="100%" height={290}>
            <LineChart data={overview.curve} margin={{ top: 10, right: 16, left: 0, bottom: 5 }}>
              <CartesianGrid stroke="#e5e7eb" strokeDasharray="3 3" />
              <XAxis
                type="number"
                dataKey="threshold"
                domain={[0, 1]}
                tickCount={11}
                stroke="#6b7280"
                fontSize={12}
              />
              <YAxis stroke="#6b7280" fontSize={12} />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#ffffff",
                  border: "1px solid #cbd5e1",
                  fontSize: "12px",
                }}
              />
              <Legend wrapperStyle={{ fontSize: "12px" }} />
              <ReferenceLine
                y={cur.max_review_capacity}
                stroke="#be123c"
                strokeDasharray="5 4"
                label={{
                  value: `Capacity Cap (${cur.max_review_capacity})`,
                  fill: "#be123c",
                  fontSize: 11,
                  position: "insideTopRight",
                }}
              />
              <ReferenceLine
                x={threshold}
                stroke="#111827"
                label={{
                  value: `τ = ${fmtThreshold(threshold)}`,
                  fill: "#111827",
                  fontSize: 11,
                  position: "insideTopLeft",
                }}
              />
              <Line
                type="monotone"
                dataKey="review_count"
                name="Review Volume"
                stroke="#1d4ed8"
                strokeWidth={2}
                dot={false}
              />
              <Line
                type="monotone"
                dataKey="correct_flags"
                name="Caught Defaults (TP)"
                stroke="#15803d"
                strokeWidth={2}
                dot={false}
              />
              <Line
                type="monotone"
                dataKey="false_flags"
                name="False Flags (FP)"
                stroke="#b45309"
                strokeWidth={2}
                dot={false}
              />
            </LineChart>
          </ResponsiveContainer>
          <p className="chart-caption">
            Red dashed line: maximum review capacity ({cur.max_review_capacity.toLocaleString()}{" "}
            accounts). Black line: the current threshold. Any τ where Review Volume sits above
            the red line overflows the queue.
          </p>
        </div>

        <div className="panel">
          <div className="section-head">
            <div className="section-title">Top 10 Standardized Logistic Regression Coefficients</div>
          </div>
          <ResponsiveContainer width="100%" height={290}>
            <BarChart
              data={topFeatures}
              layout="vertical"
              margin={{ top: 5, right: 16, left: 26, bottom: 5 }}
            >
              <CartesianGrid stroke="#e5e7eb" strokeDasharray="3 3" />
              <XAxis type="number" stroke="#6b7280" fontSize={12} />
              <YAxis type="category" dataKey="feature" stroke="#374151" fontSize={11} width={90} />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#ffffff",
                  border: "1px solid #cbd5e1",
                  fontSize: "12px",
                }}
              />
              <ReferenceLine x={0} stroke="#9ca3af" />
              <Bar dataKey="signed" name="Standardized Weight">
                {topFeatures.map((entry, index) => (
                  <Cell key={`cell-${index}`} fill={entry.signed >= 0 ? "#be123c" : "#15803d"} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
          <p className="chart-caption">
            Red: raises predicted default odds per one standard deviation; green: lowers them.
            Caution: the six BILL_AMT features are strongly correlated, so their individual signs
            and sizes are unstable. Read them as a group. PAY_* values are ordinal delay codes
            treated as numeric.
          </p>
        </div>
      </section>

      <footer className="footer-note">
        <span>
          Model: {overview.model_name} · Split: {overview.train_size.toLocaleString()} train /{" "}
          {overview.val_size.toLocaleString()} validation / {overview.holdout_size.toLocaleString()}{" "}
          holdout
        </span>
        <span>Excluded from inputs: {overview.excluded_columns.join(", ")}</span>
      </footer>
    </div>
  );
}
