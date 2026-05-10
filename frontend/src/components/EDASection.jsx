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

function renderRunHeader({ onRun, loading, title, description, error, palette }) {
  return (
    <div style={{ display: "flex", justifyContent: "space-between", gap: "20px", alignItems: "flex-start" }}>
      <div>
        <h2 style={{ margin: 0 }}>{title}</h2>
        <p style={{ color: "#475569", maxWidth: "760px", lineHeight: 1.6 }}>{description}</p>
        {error ? <p style={{ color: palette.red, marginTop: "8px" }}>{error}</p> : null}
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
          opacity: loading ? 0.7 : 1,
        }}
      >
        {loading ? "Running..." : "Run"}
      </button>
    </div>
  );
}

export default function EDASection({
  data,
  onRun,
  loading,
  error,
  sectionCardStyle,
  palette,
}) {
  const featureStats = data?.feature_stats ?? [];
  const pearsonData = Object.entries(data?.target_correlation ?? {}).map(([feature, value]) => ({
    feature,
    value,
    fill: Math.abs(value) > 0.3 ? palette.blue : "#93c5fd",
  }));
  const ksData = featureStats.map((item) => ({
    feature: item.feature,
    value: item.ks_stat,
    shifted: item.distribution_shift,
  }));
  const shiftedFeatures = featureStats
    .filter((item) => item.distribution_shift)
    .map((item) => item.feature);

  return (
    <div style={{ display: "grid", gap: "20px" }}>
      <section style={sectionCardStyle}>
        {renderRunHeader({
          onRun,
          loading,
          title: "EDA",
          description:
            "Explora estadísticas descriptivas, correlación con el target y señales de distribution shift entre training y blind test.",
          error,
          palette,
        })}
      </section>

      <section style={sectionCardStyle}>
        <h3 style={{ marginTop: 0 }}>Estadísticas descriptivas</h3>
        <div style={{ overflowX: "auto" }}>
          <table style={{ width: "100%", borderCollapse: "collapse", minWidth: "900px" }}>
            <thead>
              <tr>
                {["feature", "mean", "std", "min", "max", "skew", "scale_group"].map((column) => (
                  <th key={column} style={{ textAlign: "left", padding: "12px", borderBottom: "1px solid #e2e8f0" }}>
                    {column}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {featureStats.map((item) => (
                <tr key={item.feature}>
                  <td style={{ padding: "12px", borderBottom: "1px solid #f1f5f9" }}>{item.feature}</td>
                  <td style={{ padding: "12px", borderBottom: "1px solid #f1f5f9" }}>{item.mean.toFixed(4)}</td>
                  <td style={{ padding: "12px", borderBottom: "1px solid #f1f5f9" }}>{item.std.toFixed(4)}</td>
                  <td style={{ padding: "12px", borderBottom: "1px solid #f1f5f9" }}>{item.min.toFixed(4)}</td>
                  <td style={{ padding: "12px", borderBottom: "1px solid #f1f5f9" }}>{item.max.toFixed(4)}</td>
                  <td style={{ padding: "12px", borderBottom: "1px solid #f1f5f9" }}>{item.skew.toFixed(4)}</td>
                  <td style={{ padding: "12px", borderBottom: "1px solid #f1f5f9" }}>{item.scale_group}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section style={sectionCardStyle}>
        <h3 style={{ marginTop: 0 }}>Pearson con target</h3>
        <div style={{ width: "100%", height: 320 }}>
          <ResponsiveContainer>
            <BarChart data={pearsonData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="feature" angle={-25} textAnchor="end" height={80} />
              <YAxis />
              <Tooltip />
              <Bar dataKey="value">
                {pearsonData.map((entry) => (
                  <Cell key={entry.feature} fill={entry.fill} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      <section style={sectionCardStyle}>
        <h3 style={{ marginTop: 0 }}>KS Statistic train vs blind</h3>
        <div style={{ width: "100%", height: 320 }}>
          <ResponsiveContainer>
            <BarChart data={ksData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="feature" angle={-25} textAnchor="end" height={80} />
              <YAxis />
              <Tooltip />
              <Bar dataKey="value">
                {ksData.map((entry) => (
                  <Cell key={entry.feature} fill={entry.shifted ? palette.red : palette.blue} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
        <p style={{ marginBottom: 0, color: "#475569" }}>
          {shiftedFeatures.length
            ? `Features con shift detectado: ${shiftedFeatures.join(", ")}`
            : "No se detectó distribution shift significativo en las features analizadas."}
        </p>
      </section>
    </div>
  );
}
