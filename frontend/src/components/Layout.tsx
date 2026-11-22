import React, { useEffect, useState } from "react";
import { NavLink, useLocation } from "react-router-dom";
import {
  Activity,
  BellRing,
  Briefcase,
  CheckSquare,
  ChevronDown,
  ChevronRight,
  Cpu,
  FlaskConical,
  GitBranch,
  Layers,
  LayoutDashboard,
  Menu,
  Network,
  PlayCircle,
  ShieldCheck,
  SlidersHorizontal,
} from "lucide-react";

const PRIMARY_NAV_ITEMS = [
  { to: "/", label: "Overview", icon: LayoutDashboard },
  { to: "/stream", label: "Banking Event Stream", icon: Layers },
  { to: "/routing", label: "Intelligent Routing", icon: GitBranch },
  { to: "/alerts", label: "Alert Center", icon: BellRing },
  { to: "/investigations", label: "Investigations", icon: Briefcase },
  { to: "/verification", label: "Three-Bank Verification", icon: CheckSquare },
  { to: "/federated-learning", label: "Federated Learning", icon: Network },
  { to: "/governance", label: "Evaluation & Governance", icon: ShieldCheck },
  { to: "/demo-walkthrough", label: "End-to-End Demo", icon: PlayCircle },
];

const ADVANCED_NAV_ITEMS = [
  { to: "/models", label: "Model Monitoring", icon: Cpu },
  { to: "/workbench", label: "APP / NPA Workbench", icon: FlaskConical },
  { to: "/demo", label: "Demo Controls", icon: SlidersHorizontal },
];

const PAGE_TITLES: Record<string, string> = {
  "/": "SAFARI — Restored APP & NPA Banking Risk Platform",
  "/stream": "Banking Event Stream (R2.1)",
  "/routing": "Intelligent Routing & Inference (R3)",
  "/alerts": "Alert Center",
  "/investigations": "Investigations",
  "/verification": "Three-Bank Delayed Verification (R4)",
  "/federated-learning": "Federated Learning Showcase (Original APP & R5)",
  "/governance": "Evaluation & Governance",
  "/demo-walkthrough": "End-to-End SAFARI Demonstration",
  "/models": "Model Monitoring",
  "/workbench": "APP / NPA Workbench",
  "/demo": "SOC Demo Controls",
};

export const Layout: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const location = useLocation();
  const isAdvancedRoute = ["/models", "/workbench", "/demo"].includes(location.pathname);
  const [advancedOpen, setAdvancedOpen] = useState<boolean>(isAdvancedRoute);
  const [mobileNavOpen, setMobileNavOpen] = useState<boolean>(false);
  const [backendStatus, setBackendStatus] = useState<"checking" | "online" | "degraded">("online");

  useEffect(() => {
    if (isAdvancedRoute) setAdvancedOpen(true);
    setMobileNavOpen(false);
  }, [isAdvancedRoute, location.pathname]);

  useEffect(() => {
    let active = true;
    const checkHealth = async () => {
      try {
        const res = await fetch("/health");
        if (!active) return;
        setBackendStatus(res.ok ? "online" : "degraded");
      } catch {
        if (active) setBackendStatus("degraded");
      }
    };
    if (typeof fetch === "function" && typeof window !== "undefined" && !import.meta.env.VITEST) {
      void checkHealth();
    }
    return () => {
      active = false;
    };
  }, []);

  const pageTitle = PAGE_TITLES[location.pathname] || "SAFARI — Banking Risk Monitoring";

  return (
    <div className="soc-shell">
      <aside
        className={`soc-sidebar${mobileNavOpen ? "" : " collapsed-mobile"}`}
        aria-label="Primary SOC Navigation"
      >
        <div className="soc-brand" style={{ justifyContent: "space-between" }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <div className="soc-brand-mark">SF</div>
            <div>
              <div className="soc-brand-title">SAFARI SOC</div>
              <div className="soc-brand-sub">Original APP &amp; NPA</div>
            </div>
          </div>
          <button
            type="button"
            className="btn mobile-nav-toggle"
            aria-label="Toggle Navigation"
            onClick={() => setMobileNavOpen((v) => !v)}
          >
            <Menu size={14} /> Menu
          </button>
        </div>

        <nav className="soc-nav">
          <div className="soc-nav-section">Original APP / NPA Pipeline</div>
          {PRIMARY_NAV_ITEMS.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              end={to === "/"}
              className={({ isActive }) => `soc-nav-link${isActive ? " active" : ""}`}
            >
              <Icon size={15} />
              <span>{label}</span>
            </NavLink>
          ))}

          <button
            type="button"
            className="soc-nav-collapse-btn"
            aria-expanded={advancedOpen}
            onClick={() => setAdvancedOpen((v) => !v)}
          >
            <span>Advanced Tools</span>
            {advancedOpen ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
          </button>

          {advancedOpen &&
            ADVANCED_NAV_ITEMS.map(({ to, label, icon: Icon }) => (
              <NavLink
                key={to}
                to={to}
                className={({ isActive }) => `soc-nav-link soc-nav-sublink${isActive ? " active" : ""}`}
              >
                <Icon size={14} />
                <span>{label}</span>
              </NavLink>
            ))}
        </nav>

        <div className="soc-sidebar-footer">
          <div style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: 4 }}>
            <Activity size={13} color={backendStatus === "degraded" ? "#f59e0b" : "#10b981"} />
            <strong style={{ color: "var(--text-primary)", fontSize: 11.5 }}>Deployed: APP_B_v1</strong>
          </div>
          <div>Read-only governance · Zero auto-promotion</div>
        </div>
      </aside>

      <div className="soc-main">
        <header className="soc-topbar">
          <div>
            <h1 className="soc-page-title">{pageTitle}</h1>
          </div>
          <div className="soc-topbar-right">
            <span className="prov-tag prov-tag-deployed">CURRENTLY DEPLOYED: APP_B_v1</span>
            <span
              className={`badge ${backendStatus === "degraded" ? "pill-demo" : "pill-live"}`}
              data-testid="backend-health-indicator"
            >
              {backendStatus === "degraded" ? "Backend Degraded" : "Backend Healthy"}
            </span>
          </div>
        </header>

        <main className="soc-content">
          <div className="soc-container">{children}</div>
        </main>
      </div>
    </div>
  );
};
