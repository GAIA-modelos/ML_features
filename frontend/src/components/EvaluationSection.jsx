import React from "react";
import {
  Area,
  ComposedChart,
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

function Header({ onRun, loading, error, palette }) {
  return (
    <div style={{ display: "flex", justifyContent: "space-between", gap: "20px", alignItems: "flex-start" }}>
      <div>
        <h2 style={{ margin: 0 }}>Evaluation</h2>
        <p style={{ color: "#475569", maxWidth: "760px", lineHeight: 1.6 }}>
          Evalúa el modelo final en holdout 80/20, diagnostica residuales y compara el rendimiento con el techo teórico de R².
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

function MetricCard({ label, value }) {
  return (
    <div style={{ background: "#ffffff", border: "1px solid #e2e8f0", borderRadius: "14px", padding: "16px" }}>
      <div style={{ color: "#475569", fontSize: "0.9rem" }}>{label}</div>
      <div style={{ marginTop: "8px", fontSize: "1.6rem", fontWeight: 800 }}>{value}</div>
    </div>
  );
}

export default function EvaluationSection({
  data,
  onRun,
  loading,
  error,
  sectionCardStyle,
  palette,
}) {
  const metrics = data?.metrics ?? {};
  const residualChartData = (data?.residuals_vs_predicted?.y_pred ?? []).map((yPred, index) => ({
    yPred,
    residual: data?.residuals_vs_predicted?.residuals?.[index] ?? 0,
  }));
  const learningCurveData = (data?.learning_curves?.train_sizes ?? []).map((trainSize, index) => ({
    trainSize,
    trainMean: data?.learning_curves?.train_mean?.[index] ?? 0,
    trainStd: data?.learning_curves?.train_std?.[index] ?? 0,
    valMean: data?.learning_curves?.val_mean?.[index] ?? 0,
    valStd: data?.learning_curves?.val_std?.[index] ?? 0,
    trainUpper: (data?.learning_curves?.train_mean?.[index] ?? 0) + (data?.learning_curves?.train_std?.[index] ?? 0),
    trainLower: (data?.learning_curves?.train_mean?.[index] ?? 0) - (data?.learning_curves?.train_std?.[index] ?? 0),
    valUpper: (data?.learning_curves?.val_mean?.[index] ?? 0) + (data?.learning_curves?.val_std?.[index] ?? 0),
    valLower: (data?.learning_curves?.val_mean?.[index] ?? 0) - (data?.learning_curves?.val_std?.[index] ?? 0),
  }));
  const residualFeatureRows = Object.entries(data?.residuals_vs_features ?? {});
  const performanceColor =
    data?.performance_label === "EXCELLENT"
      ? palette.green
      : data?.performance_label === "GOOD"
        ? palette.blue
        : palette.red;

  return (
    <div style={{ display: "grid", gap: "20px" }}>
      <section style={sectionCardStyle}>
        <Header onRun={onRun} loading={loading} error={error} palette={palette} />
      </section>

      <section style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))", gap: "16px" }}>
        <MetricCard label="R²" value={Number(metrics.r2 ?? 0).toFixed(4)} />
        <MetricCard label="R² ajustado" value={Number(metrics.r2_adj ?? 0).toFixed(4)} />
        <MetricCard label="RMSE" value={Number(metrics.rmse ?? 0).toFixed(4)} />
        <MetricCard label="MAE" value={Number(metrics.mae ?? 0).toFixed(4)} />
        <MetricCard label="AIC" value={Number(metrics.aic ?? 0).toFixed(2)} />
        <MetricCard label="BIC" value={Number(metrics.bic ?? 0).toFixed(2)} />
      </section>

      <section style={sectionCardStyle}>
        <h3 style={{ marginTop: 0 }}>Gap al techo teórico</h3>
        <div
          style={{
            borderRadius: "16px",
            background: `${performanceColor}18`,
            color: performanceColor,
            padding: "18px",
            fontWeight: 800,
            display: "grid",
            gap: "8px",
          }}
        >
          <span>Techo teórico: {Number(data?.theoretical_ceiling ?? 0).toFixed(2)}</span>
          <span>Gap: {Number(data?.gap_to_ceiling ?? 0).toFixed(4)}</span>
          <span>Label: {data?.performance_label ?? "N/A"}</span>
        </div>
      </section>

      <section style={sectionCardStyle}>
        <h3 style={{ marginTop: 0 }}>Residuales vs predichos</h3>
        <div style={{ width: "100%", height: 340 }}>
          <ResponsiveContainer>
            <ScatterChart>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="yPred" name="yPred" />
              <YAxis dataKey="residual" name="residual" />
              <Tooltip cursor={{ strokeDasharray: "3 3" }} />
              <ReferenceLine y={0} stroke={palette.red} strokeDasharray="5 5" />
              <Scatter data={residualChartData} fill={palette.blue} />
            </ScatterChart>
          </ResponsiveContainer>
        </div>
      </section>

      <section style={sectionCardStyle}>
        <h3 style={{ marginTop: 0 }}>Learning curves</h3>
        <div style={{ width: "100%", height: 340 }}>
          <ResponsiveContainer>
            <ComposedChart data={learningCurveData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="trainSize" />
              <YAxis />
              <Tooltip />
              <Area type="monotone" dataKey="trainUpper" stroke="none" fill="#bfdbfe" />
              <Area type="monotone" dataKey="valUpper" stroke="none" fill="#bbf7d0" />
              <Line type="monotone" dataKey="trainMean" stroke={palette.blue} strokeWidth={3} dot={false} />
              <Line type="monotone" dataKey="valMean" stroke={palette.green} strokeWidth={3} dot={false} />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      </section>

      <section style={sectionCardStyle}>
        <h3 style={{ marginTop: 0 }}>Correlación residuales vs features</h3>
        <div style={{ overflowX: "auto" }}>
          <table style={{ width: "100%", borderCollapse: "collapse" }}>
            <thead>
              <tr>
                {["feature", "correlation", "flag"].map((column) => (
                  <th key={column} style={{ textAlign: "left", padding: "12px", borderBottom: "1px solid #e2e8f0" }}>
                    {column}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {residualFeatureRows.map(([feature, values]) => (
                <tr key={feature}>
                  <td style={{ padding: "12px", borderBottom: "1px solid #f1f5f9" }}>{feature}</td>
                  <td style={{ padding: "12px", borderBottom: "1px solid #f1f5f9" }}>{Number(values.correlation ?? 0).toFixed(4)}</td>
                  <td style={{ padding: "12px", borderBottom: "1px solid #f1f5f9", color: values.unexplained_flag ? palette.red : palette.green }}>
                    {values.unexplained_flag ? "unexplained" : "ok"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))", gap: "16px" }}>
        <div style={sectionCardStyle}>
          <h3 style={{ marginTop: 0 }}>Heterocedasticidad</h3>
          <p style={{ color: (data?.residuals_vs_predicted?.heteroscedasticity_flag ? palette.red : palette.green), fontWeight: 700 }}>
            Corr: {Number(data?.residuals_vs_predicted?.heteroscedasticity_corr ?? 0).toFixed(4)}
          </p>
          <p style={{ marginBottom: 0 }}>
            {data?.residuals_vs_predicted?.heteroscedasticity_flag ? "Flag detectado" : "Sin señal fuerte"}
          </p>
        </div>
        <div style={sectionCardStyle}>
          <h3 style={{ marginTop: 0 }}>Normalidad residual</h3>
          <p style={{ color: (data?.qq_data?.normality_flag ? palette.green : palette.red), fontWeight: 700 }}>
            Shapiro p: {Number(data?.qq_data?.shapiro_p ?? 0).toFixed(4)}
          </p>
          <p style={{ marginBottom: 0 }}>
            {data?.qq_data?.normality_flag ? "Residuales compatibles con normalidad" : "Residuales no normales"}
          </p>
        </div>
      </section>
    </div>
  );
}
