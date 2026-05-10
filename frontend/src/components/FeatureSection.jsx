import React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

function Header({ onRun, loading, error, palette }) {
  return (
    <div style={{ display: "flex", justifyContent: "space-between", gap: "20px", alignItems: "flex-start" }}>
      <div>
        <h2 style={{ margin: 0 }}>Feature Selection</h2>
        <p style={{ color: "#475569", maxWidth: "760px", lineHeight: 1.6 }}>
          Compara Mutual Information, mRMR, correlación de Pearson, LASSO y análisis de no linealidad para construir el consenso final.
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

export default function FeatureSection({
  data,
  onRun,
  loading,
  error,
  sectionCardStyle,
  palette,
}) {
  const selectedFeatures = new Set(data?.consensus_selected ?? []);
  const noiseFeatures = new Set(data?.noise_features ?? []);
  const miData = Object.entries(data?.mutual_information ?? {}).map(([feature, value]) => ({
    feature,
    value,
    fill: selectedFeatures.has(feature)
      ? palette.green
      : noiseFeatures.has(feature)
        ? palette.red
        : palette.blue,
  }));
  const mrmrData = (data?.mrmr_ranking ?? []).map((feature, index) => ({
    feature,
    rankScore: (data?.mrmr_ranking?.length ?? 0) - index,
  }));
  const nonLinearRows = Object.entries(data?.nonlinearity_analysis ?? {}).map(([feature, values]) => ({
    feature,
    ...values,
  }));
  const reasoningEntries = Object.entries(data?.consensus_reasoning ?? {});

  return (
    <div style={{ display: "grid", gap: "20px" }}>
      <section style={sectionCardStyle}>
        <Header onRun={onRun} loading={loading} error={error} palette={palette} />
      </section>

      <section style={sectionCardStyle}>
        <h3 style={{ marginTop: 0 }}>Mutual Information</h3>
        <div style={{ width: "100%", height: 340 }}>
          <ResponsiveContainer>
            <BarChart data={miData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="feature" angle={-25} textAnchor="end" height={80} />
              <YAxis />
              <Tooltip />
              <Bar dataKey="value">
                {miData.map((entry) => (
                  <Cell key={entry.feature} fill={entry.fill} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      <section style={sectionCardStyle}>
        <h3 style={{ marginTop: 0 }}>mRMR ranking</h3>
        <div style={{ width: "100%", height: 340 }}>
          <ResponsiveContainer>
            <BarChart data={mrmrData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="feature" angle={-25} textAnchor="end" height={80} />
              <YAxis />
              <Tooltip />
              <Bar dataKey="rankScore" fill={palette.blue} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      <section style={sectionCardStyle}>
        <h3 style={{ marginTop: 0 }}>No-linealidad</h3>
        <div style={{ overflowX: "auto" }}>
          <table style={{ width: "100%", borderCollapse: "collapse", minWidth: "860px" }}>
            <thead>
              <tr>
                {["feature", "MI", "Pearson²", "ratio", "is_nonlinear"].map((column) => (
                  <th key={column} style={{ textAlign: "left", padding: "12px", borderBottom: "1px solid #e2e8f0" }}>
                    {column}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {nonLinearRows.map((item) => (
                <tr key={item.feature}>
                  <td style={{ padding: "12px", borderBottom: "1px solid #f1f5f9" }}>{item.feature}</td>
                  <td style={{ padding: "12px", borderBottom: "1px solid #f1f5f9" }}>{item.mi.toFixed(4)}</td>
                  <td style={{ padding: "12px", borderBottom: "1px solid #f1f5f9" }}>{item.pearson_sq.toFixed(4)}</td>
                  <td style={{ padding: "12px", borderBottom: "1px solid #f1f5f9" }}>{item.ratio.toFixed(4)}</td>
                  <td style={{ padding: "12px", borderBottom: "1px solid #f1f5f9", color: item.is_nonlinear ? palette.green : "#475569" }}>
                    {item.is_nonlinear ? "True" : "False"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section style={sectionCardStyle}>
        <h3 style={{ marginTop: 0 }}>Consenso final</h3>
        <div style={{ display: "grid", gap: "14px" }}>
          {reasoningEntries.map(([feature, reason]) => {
            const badgeColor = selectedFeatures.has(feature)
              ? palette.green
              : noiseFeatures.has(feature)
                ? palette.red
                : palette.blue;
            const badgeLabel = selectedFeatures.has(feature)
              ? "SELECCIONADA"
              : noiseFeatures.has(feature)
                ? "RUIDO"
                : "DESCARTADA";

            return (
              <div
                key={feature}
                style={{
                  border: "1px solid #e2e8f0",
                  borderRadius: "14px",
                  padding: "14px 16px",
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", gap: "16px", alignItems: "center" }}>
                  <strong>{feature}</strong>
                  <span
                    style={{
                      background: `${badgeColor}15`,
                      color: badgeColor,
                      padding: "6px 10px",
                      borderRadius: "999px",
                      fontWeight: 700,
                      fontSize: "0.82rem",
                    }}
                  >
                    {badgeLabel}
                  </span>
                </div>
                <p style={{ margin: "10px 0 0 0", color: "#475569", lineHeight: 1.6 }}>{reason}</p>
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
}
