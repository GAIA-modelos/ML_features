import React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ErrorBar,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

function Header({ onRun, loading, error, palette }) {
  return (
    <div style={{ display: "flex", justifyContent: "space-between", gap: "20px", alignItems: "flex-start" }}>
      <div>
        <h2 style={{ margin: 0 }}>Modeling</h2>
        <p style={{ color: "#475569", maxWidth: "760px", lineHeight: 1.6 }}>
          Compara modelos base por R² en cross-validation, optimiza los mejores con Bayesian Optimization y resume el ganador final.
        </p>
        {error ? <p style={{ color: palette.red }}>{error}</p> : null}
      </div>
      <button
        onClick={onRun}
        disabled={loading}
        style={{
          background: palette.blue,
          color: "#ffffff",
          border: "none",
          borderRadius: "12px",
          padding: "12px 18px",
          fontWeight: 700,
          cursor: loading ? "not-allowed" : "pointer",
        }}
      >
        {loading ? "Running..." : "Run"}
      </button>
    </div>
  );
}

function buildWilcoxonMatrix(pvalues) {
  return Object.entries(pvalues ?? {}).map(([pair, value]) => ({ pair, value }));
}

export default function ModelSection({
  data,
  onRun,
  loading,
  error,
  sectionCardStyle,
  palette,
}) {
  const baselineData = Object.entries(data?.baseline_scores ?? {}).map(([modelName, values]) => ({
    modelName,
    mean: values.mean,
    std: values.std,
  }));
  const winner = data?.winner ?? {};
  const convergenceEntry = Object.entries(data?.bayesian_opt ?? {})[0];
  const convergenceData = convergenceEntry
    ? convergenceEntry[1].convergence.map(([trial, bestScore]) => ({ trial, bestScore }))
    : [];
  const featureImportanceData = Object.entries(data?.feature_importance ?? {}).map(([feature, value]) => ({
    feature,
    value,
  }));
  const wilcoxonRows = buildWilcoxonMatrix(data?.wilcoxon_pvalues);

  return (
    <div style={{ display: "grid", gap: "20px" }}>
      <section style={sectionCardStyle}>
        <Header onRun={onRun} loading={loading} error={error} palette={palette} />
      </section>

      <section style={sectionCardStyle}>
        <h3 style={{ marginTop: 0 }}>CV R² por modelo</h3>
        <div style={{ width: "100%", height: 340 }}>
          <ResponsiveContainer>
            <BarChart data={baselineData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="modelName" angle={-20} textAnchor="end" height={90} />
              <YAxis />
              <Tooltip />
              <Bar dataKey="mean" fill={palette.blue}>
                <ErrorBar dataKey="std" width={5} strokeWidth={2} stroke="#1e293b" />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      <section style={sectionCardStyle}>
        <h3 style={{ marginTop: 0 }}>Convergencia de Bayesian Optimization</h3>
        <div style={{ width: "100%", height: 320 }}>
          <ResponsiveContainer>
            <LineChart data={convergenceData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="trial" />
              <YAxis />
              <Tooltip />
              <Line type="monotone" dataKey="bestScore" stroke={palette.green} strokeWidth={3} dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </section>

      <section style={sectionCardStyle}>
        <h3 style={{ marginTop: 0 }}>Wilcoxon p-values</h3>
        <div style={{ display: "grid", gap: "10px" }}>
          {wilcoxonRows.map((row) => (
            <div
              key={row.pair}
              style={{
                display: "flex",
                justifyContent: "space-between",
                gap: "14px",
                padding: "12px 14px",
                borderRadius: "12px",
                background: row.value < 0.05 ? "#dcfce7" : "#fee2e2",
                color: row.value < 0.05 ? palette.green : palette.red,
                fontWeight: 700,
              }}
            >
              <span>{row.pair}</span>
              <span>{row.value.toFixed(6)}</span>
            </div>
          ))}
        </div>
      </section>

      <section style={sectionCardStyle}>
        <h3 style={{ marginTop: 0 }}>Modelo ganador</h3>
        <div style={{ display: "grid", gap: "10px" }}>
          <p style={{ margin: 0 }}><strong>Nombre:</strong> {winner.model_name}</p>
          <p style={{ margin: 0 }}><strong>CV R² mean:</strong> {Number(winner.cv_r2_mean ?? 0).toFixed(4)}</p>
          <p style={{ margin: 0 }}><strong>CV R² std:</strong> {Number(winner.cv_r2_std ?? 0).toFixed(4)}</p>
          <pre style={{ margin: 0, background: "#eff6ff", padding: "14px", borderRadius: "12px", overflowX: "auto" }}>
            {JSON.stringify(winner.params ?? {}, null, 2)}
          </pre>
        </div>
      </section>

      <section style={sectionCardStyle}>
        <h3 style={{ marginTop: 0 }}>Feature importance del modelo ganador</h3>
        <div style={{ width: "100%", height: 320 }}>
          <ResponsiveContainer>
            <BarChart data={featureImportanceData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="feature" />
              <YAxis />
              <Tooltip />
              <Bar dataKey="value" fill={palette.blue} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>
    </div>
  );
}
