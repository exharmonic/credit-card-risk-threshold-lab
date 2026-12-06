import { useEffect, useState } from "react";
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

const API_BASE = "http://localhost:8000";

function pct(val) {
  return `${(val * 100).toFixed(1)}%`;
}

export default function App() {
  const [overview, setOverview] = useState(null);
  const [threshold, setThreshold] = useState(0.5);
  const [capacityRate, setCapacityRate] = useState(0.15);
  const [evalData, setEvalData] = useState(null);
  const [cmpA, setCmpA] = useState(0.37);
  const [cmpB, setCmpB] = useState(0.5);
  const [compareData, setCompareData] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    fetch(`${API_BASE}/api/overview?capacity_rate=${capacityRate}`)
      .then((r) => {
        if (!r.ok) throw new Error("Failed to load model overview");
        return r.json();
      })
      .then((data) => {
        setOverview(data);
        setCmpA(data.recommended.threshold);
        setError("");
      })
      .catch((err) => setError(err.message));
  }, [capacityRate]);

  useEffect(() => {
    fetch(`${API_BASE}/api/evaluate?threshold=${threshold}&capacity_rate=${capacityRate}`)
      .then((r) => {
        if (!r.ok) throw new Error("Failed to evaluate threshold");
        return r.json();
      })
      .then((data) => {
        setEvalData(data);
        setError("");
      })
      .catch((err) => setError(err.message));
  }, [threshold, capacityRate]);

  useEffect(() => {
    fetch(`${API_BASE}/api/compare`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ thresholds: [cmpA, cmpB], capacity_rate: capacityRate }),
    })
      .then((r) => {
        if (!r.ok) throw new Error("Failed to compare thresholds");
        return r.json();
      })
      .then((data) => setCompareData(data))
      .catch((err) => setError(err.message));
  }, [cmpA, cmpB, capacityRate]);

  if (error) {
    return (
      <div className="app-shell">
        <div className="error-banner">
          Backend error: {error}. Verify FastAPI is running on <code>{API_BASE}</code>.
        </div>
      </div>
    );
  }

  if (!overview || !evalData) {
    return <div className="app-shell">Loading holdout scores...</div>;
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
      <header className="header">
        <div>
          <div className="eyebrow">Model Validation Workbench</div>
          <h1>Credit Card Risk Threshold Lab</h1>
          <p className="subtitle">
            Backtesting manual review queue cutoffs on a fixed 20% stratified holdout set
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
          <label>
            <span>Decision Threshold (τ)</span>
            <span className={`status-tag ${cur.within_capacity ? "tag-ok" : "tag-over"}`}>
              {cur.within_capacity ? "WITHIN CAPACITY" : "EXCEEDS CAPACITY"} ·{" "}
              {pct(cur.capacity_utilization)}
            </span>
          </label>
          <div className="slider-row">
            <input
              type="range"
              min="0.05"
              max="0.95"
              step="0.01"
              value={threshold}
              onChange={(e) => setThreshold(Number(e.target.value))}
            />
            <input
              className="num-input"
              type="number"
              min="0"
              max="1"
              step="0.01"
              value={threshold}
              onChange={(e) => {
                const v = Math.min(1, Math.max(0, Number(e.target.value) || 0));
                setThreshold(v);
              }}
            />
          </div>
          <div className="preset-row">
            <button className="btn btn-primary" onClick={() => setThreshold(rec.threshold)}>
              Set Capacity-Optimal ({rec.threshold})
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
          <label>
            <span>Manual Review Capacity (% of Holdout)</span>
            <span className="mono" style={{ fontSize: "0.82rem", color: "#4b5563" }}>
              Limit: {cur.max_review_capacity.toLocaleString()} accounts
            </span>
          </label>
          <div className="slider-row">
            <input
              type="range"
              min="0.05"
              max="0.40"
              step="0.01"
              value={capacityRate}
              onChange={(e) => setCapacityRate(Number(e.target.value))}
            />
            <input
              className="num-input"
              type="number"
              min="1"
              max="100"
              step="1"
              value={Math.round(capacityRate * 100)}
              onChange={(e) => {
                const v = Math.min(100, Math.max(1, Number(e.target.value) || 15));
                setCapacityRate(v / 100);
              }}
            />
          </div>
          <div className="preset-row">
            Best feasible cutoff at {pct(capacityRate)} cap:{" "}
            <strong className="mono">τ = {rec.threshold}</strong> ({rec.correct_flags} /{" "}
            {rec.observed_defaults} defaults caught)
          </div>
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
            Precision: {pct(cur.precision)} · FPR: {pct(cur.false_positive_rate)}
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
            Side-by-Side Threshold Comparison ({pct(capacityRate)} Review Capacity)
          </div>
          <div className="compare-inputs">
            <span>Threshold A:</span>
            <input
              className="num-input"
              type="number"
              min="0"
              max="1"
              step="0.01"
              value={cmpA}
              onChange={(e) => setCmpA(Math.min(1, Math.max(0, Number(e.target.value) || 0)))}
            />
            <span>Threshold B:</span>
            <input
              className="num-input"
              type="number"
              min="0"
              max="1"
              step="0.01"
              value={cmpB}
              onChange={(e) => setCmpB(Math.min(1, Math.max(0, Number(e.target.value) || 0)))}
            />
            <button
              className="btn"
              onClick={() => {
                setCmpA(rec.threshold);
                setCmpB(0.5);
              }}
            >
              Reset (Optimal vs 0.50)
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
                        <strong>{row.threshold.toFixed(2)}</strong>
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
              <strong>Validation Note:</strong> Under a {pct(capacityRate)} review cap (max{" "}
              {rec.max_review_capacity.toLocaleString()} accounts),{" "}
              <strong className="mono">τ = {rowA.threshold.toFixed(2)}</strong>{" "}
              {rowA.within_capacity ? "stays within capacity" : "exceeds capacity"} and catches{" "}
              <strong className="mono">{rowA.correct_flags}</strong> defaults vs{" "}
              <strong className="mono">{rowB.correct_flags}</strong> at{" "}
              <strong className="mono">τ = {rowB.threshold.toFixed(2)}</strong> (
              {rowA.correct_flags - rowB.correct_flags >= 0 ? "+" : ""}
              {rowA.correct_flags - rowB.correct_flags} caught defaults,{" "}
              {rowA.false_flags - rowB.false_flags >= 0 ? "+" : ""}
              {rowA.false_flags - rowB.false_flags} false flags). The capacity-optimal operating
              point is <strong className="mono">τ = {rec.threshold.toFixed(2)}</strong> (
              {pct(rec.recall)} recall).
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
              <XAxis dataKey="threshold" stroke="#6b7280" fontSize={12} />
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
            Dashed line marks the maximum review capacity ({cur.max_review_capacity.toLocaleString()}{" "}
            accounts). Any threshold where Review Volume rises above it overflows the queue.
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
                  <Cell
                    key={`cell-${index}`}
                    fill={entry.signed >= 0 ? "#be123c" : "#15803d"}
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
          <p className="chart-caption">
            Positive weights (red) increase predicted default odds; negative weights (green) reduce
            default odds per standard deviation increase.
          </p>
        </div>
      </section>

      <footer className="footer-note">
        <span>Model: {overview.model_name}</span>
        <span>Excluded from inputs: {overview.excluded_columns.join(", ")}</span>
      </footer>
    </div>
  );
}
