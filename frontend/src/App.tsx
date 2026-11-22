import React from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { Layout } from "./components/Layout";
import { OverviewPage } from "./pages/OverviewPage";
import { BankingEventStreamPage } from "./pages/BankingEventStreamPage";
import { RoutingInspectorPage } from "./pages/RoutingInspectorPage";
import { AlertCenterPage } from "./pages/AlertCenterPage";
import { InvestigationsPage } from "./pages/InvestigationsPage";
import { ThreeBankVerificationPage } from "./pages/ThreeBankVerificationPage";
import { FederatedLearningPage } from "./pages/FederatedLearningPage";
import { GovernancePage } from "./pages/GovernancePage";
import { EndToEndDemoPage } from "./pages/EndToEndDemoPage";
import { ModelMonitoringPage } from "./pages/ModelMonitoringPage";
import { WorkbenchPage } from "./pages/WorkbenchPage";
import { DemoControlsPage } from "./pages/DemoControlsPage";

export const AppRoutes: React.FC = () => (
  <Layout>
    <Routes>
      {/* Core 9-Section Restored SAFARI APP & NPA Navigation */}
      <Route path="/" element={<OverviewPage />} />
      <Route path="/stream" element={<BankingEventStreamPage />} />
      <Route path="/routing" element={<RoutingInspectorPage />} />
      <Route path="/alerts" element={<AlertCenterPage />} />
      <Route path="/investigations" element={<InvestigationsPage />} />
      <Route path="/verification" element={<ThreeBankVerificationPage />} />
      <Route path="/federated-learning" element={<FederatedLearningPage />} />
      <Route path="/governance" element={<GovernancePage />} />
      <Route path="/demo-walkthrough" element={<EndToEndDemoPage />} />

      {/* Backward-Compatible Advanced / Isolated Tools */}
      <Route path="/models" element={<ModelMonitoringPage />} />
      <Route path="/workbench" element={<WorkbenchPage />} />
      <Route path="/demo" element={<DemoControlsPage />} />

      {/* Retired AgentDS / SynSEPA routes cleanly redirect to Overview */}
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  </Layout>
);

export const App: React.FC = () => (
  <BrowserRouter>
    <AppRoutes />
  </BrowserRouter>
);

export default App;
