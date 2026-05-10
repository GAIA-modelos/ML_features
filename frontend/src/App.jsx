import React, { useEffect, useState } from "react";
import EDASection from "./components/EDASection.jsx";
import FeatureSection from "./components/FeatureSection.jsx";
import ModelSection from "./components/ModelSection.jsx";
import EvaluationSection from "./components/EvaluationSection.jsx";
import PredictionSection from "./components/PredictionSection.jsx";
import { getResult, runModule } from "./api/client.js";

const sections = [
  { key: "eda", label: "EDA" },
  { key: "feature-selection", label: "Feature Selection" },
  { key: "modeling", label: "Modeling" },
  { key: "evaluation", label: "Evaluation" },
  { key: "prediction", label: "Prediction" },
];

const palette = {
  blue: "#2563eb",
  green: "#16a34a",
  red: "#dc2626",
  grayBg: "#f8fafc",
  grayText: "#475569",
  border: "#e2e8f0",
};

const appShellStyle = {
  minHeight: "100vh",
  background: palette.grayBg,
  color: "#0f172a",
  fontFamily: "system-ui, sans-serif",
};

const layoutStyle = {
  display: "grid",
  gridTemplateColumns: "280px 1fr",
  minHeight: "100vh",
};

const sidebarStyle = {
  background: "#ffffff",
  borderRight: `1px solid ${palette.border}`,
  padding: "24px 20px",
  position: "sticky",
  top: 0,
  height: "100vh",
};

const mainStyle = {
  padding: "28px",
};

const spinnerStyle = {
  width: "18px",
  height: "18px",
  border: "2px solid #bfdbfe",
  borderTop: `2px solid ${palette.blue}`,
  borderRadius: "999px",
  display: "inline-block",
  animation: "spin 0.8s linear infinite",
};

const sectionCardStyle = {
  background: "#ffffff",
  borderRadius: "18px",
  boxShadow: "0 10px 30px rgba(15, 23, 42, 0.08)",
  border: `1px solid ${palette.border}`,
  padding: "24px",
};

function sectionLabelFromKey(sectionKey) {
  return sections.find((section) => section.key === sectionKey)?.label ?? sectionKey;
}

function runEndpointForSection(sectionKey) {
  return runModule(sectionKey);
}

function resultEndpointForSection(sectionKey) {
  return getResult(sectionKey);
}

export default function App() {
  const [activeSection, setActiveSection] = useState("eda");
  const [resultsBySection, setResultsBySection] = useState({
    eda: null,
    "feature-selection": null,
    modeling: null,
    evaluation: null,
    prediction: null,
  });
  const [loadingBySection, setLoadingBySection] = useState({
    eda: false,
    "feature-selection": false,
    modeling: false,
    evaluation: false,
    prediction: false,
  });
  const [errorBySection, setErrorBySection] = useState({
    eda: "",
    "feature-selection": "",
    modeling: "",
    evaluation: "",
    prediction: "",
  });

  useEffect(() => {
    sections.forEach(async (section) => {
      try {
        const response = await resultEndpointForSection(section.key);
        setResultsBySection((previousState) => ({
          ...previousState,
          [section.key]: response.data,
        }));
      } catch {
        return;
      }
    });
  }, []);

  async function handleRunSection(sectionKey) {
    setLoadingBySection((previousState) => ({
      ...previousState,
      [sectionKey]: true,
    }));
    setErrorBySection((previousState) => ({
      ...previousState,
      [sectionKey]: "",
    }));

    try {
      const response = await runEndpointForSection(sectionKey);
      setResultsBySection((previousState) => ({
        ...previousState,
        [sectionKey]: response.data,
      }));
    } catch (error) {
      const errorMessage =
        error?.response?.data?.detail ??
        `No fue posible ejecutar ${sectionLabelFromKey(sectionKey)}.`;
      setErrorBySection((previousState) => ({
        ...previousState,
        [sectionKey]: errorMessage,
      }));
    } finally {
      setLoadingBySection((previousState) => ({
        ...previousState,
        [sectionKey]: false,
      }));
    }
  }

  function renderActiveSection() {
    const sharedProps = {
      onRun: () => handleRunSection(activeSection),
      loading: loadingBySection[activeSection],
      error: errorBySection[activeSection],
      data: resultsBySection[activeSection],
      sectionCardStyle,
      palette,
    };

    if (activeSection === "eda") {
      return <EDASection {...sharedProps} />;
    }
    if (activeSection === "feature-selection") {
      return <FeatureSection {...sharedProps} />;
    }
    if (activeSection === "modeling") {
      return <ModelSection {...sharedProps} />;
    }
    if (activeSection === "evaluation") {
      return <EvaluationSection {...sharedProps} />;
    }
    return <PredictionSection {...sharedProps} />;
  }

  return (
    <main style={appShellStyle}>
      <style>{`
        @keyframes spin {
          from { transform: rotate(0deg); }
          to { transform: rotate(360deg); }
        }
        @media (max-width: 1024px) {
          .app-layout {
            grid-template-columns: 1fr;
          }
          .app-sidebar {
            position: relative;
            height: auto;
            border-right: none;
            border-bottom: 1px solid ${palette.border};
          }
        }
      `}</style>
      <div className="app-layout" style={layoutStyle}>
        <aside className="app-sidebar" style={sidebarStyle}>
          <div>
            <h1 style={{ margin: "0 0 8px 0", fontSize: "1.5rem" }}>
              ML Challenge
            </h1>
            <p style={{ margin: 0, color: palette.grayText, lineHeight: 1.5 }}>
              Dashboard modular para ejecutar y revisar los resultados de cada etapa.
            </p>
          </div>

          <nav style={{ marginTop: "28px", display: "grid", gap: "10px" }}>
            {sections.map((section) => {
              const isActive = activeSection === section.key;
              return (
                <button
                  key={section.key}
                  onClick={() => setActiveSection(section.key)}
                  style={{
                    textAlign: "left",
                    padding: "14px 16px",
                    borderRadius: "14px",
                    border: isActive
                      ? `1px solid ${palette.blue}`
                      : `1px solid ${palette.border}`,
                    background: isActive ? "#dbeafe" : "#ffffff",
                    color: isActive ? palette.blue : "#0f172a",
                    fontWeight: 700,
                    cursor: "pointer",
                  }}
                >
                  {section.label}
                </button>
              );
            })}
          </nav>

          <div style={{ marginTop: "28px", color: palette.grayText, fontSize: "0.95rem" }}>
            {loadingBySection[activeSection] ? (
              <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
                <span style={spinnerStyle} />
                <span>Ejecutando {sectionLabelFromKey(activeSection)}...</span>
              </div>
            ) : (
              <span>Selecciona una sección y ejecuta su módulo.</span>
            )}
          </div>
        </aside>

        <section style={mainStyle}>{renderActiveSection()}</section>
      </div>
    </main>
  );
}
