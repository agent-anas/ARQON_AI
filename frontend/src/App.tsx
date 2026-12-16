import { lazy, Suspense, useEffect, useState } from 'react'
import { Navigate, Route, Routes, useLocation } from 'react-router-dom'
import { LoaderCircle } from 'lucide-react'
import { Sidebar } from './components/Sidebar'
import { Topbar } from './components/Topbar'
import { WorkspaceProvider } from './context/WorkspaceContext'

const DashboardPage = lazy(() => import('./pages/DashboardPage').then((module) => ({ default: module.DashboardPage })))
const DatasetsPage = lazy(() => import('./pages/DatasetsPage').then((module) => ({ default: module.DatasetsPage })))
const DatasetDetailPage = lazy(() => import('./pages/DatasetDetailPage').then((module) => ({ default: module.DatasetDetailPage })))
const MonitoringPage = lazy(() => import('./pages/MonitoringPage').then((module) => ({ default: module.MonitoringPage })))
const RecommendationsPage = lazy(() => import('./pages/RecommendationsPage').then((module) => ({ default: module.RecommendationsPage })))
const UnavailablePage = lazy(() => import('./pages/UnavailablePage').then((module) => ({ default: module.UnavailablePage })))

function Workspace() {
  const [mobileOpen, setMobileOpen] = useState(false)
  const [collapsed, setCollapsed] = useState(false)
  const { pathname } = useLocation()

  useEffect(() => {
    const title = pathname === '/dashboard'
      ? 'Overview'
      : pathname === '/datasets'
        ? 'Data workspace'
        : pathname.startsWith('/datasets/')
          ? 'Dataset details'
          : pathname === '/monitoring'
            ? 'Model monitoring'
            : pathname === '/recommendations'
              ? 'Experiment intelligence'
              : pathname === '/experiments'
                ? 'Experiment history'
                : pathname === '/models'
                  ? 'Model registry'
                  : pathname === '/explainability'
                    ? 'Explainability'
                    : 'Workspace settings'
    document.title = `ARQON AI | ${title}`
  }, [pathname])

  return (
    <div className={`workspace-shell${collapsed ? ' workspace-shell--collapsed' : ''}`}>
      <Sidebar
        collapsed={collapsed}
        onToggleCollapsed={() => setCollapsed((value) => !value)}
        mobileOpen={mobileOpen}
        onClose={() => setMobileOpen(false)}
      />
      <div className="app-content">
        <Topbar onMenuClick={() => setMobileOpen(true)} />
        <main className="page-main" id="main-content">
          <Suspense fallback={<div className="route-loading"><LoaderCircle className="spin" size={18} /> Loading workspace...</div>}>
            <Routes>
              <Route path="/dashboard" element={<DashboardPage />} />
              <Route path="/datasets/:datasetId" element={<DatasetDetailPage />} />
              <Route path="/datasets" element={<DatasetsPage />} />
              <Route path="/monitoring" element={<MonitoringPage />} />
              <Route path="/recommendations" element={<RecommendationsPage />} />
              <Route path="/experiments" element={<UnavailablePage />} />
              <Route path="/models" element={<UnavailablePage />} />
              <Route path="/explainability" element={<UnavailablePage />} />
              <Route path="/settings" element={<UnavailablePage />} />
              <Route path="/" element={<Navigate to="/dashboard" replace />} />
              <Route path="*" element={<Navigate to="/dashboard" replace />} />
            </Routes>
          </Suspense>
        </main>
        <footer className="app-footer">
          <span>ARQON AI <i /> Research intelligence workspace</span>
          <span>Evidence-led · Human-directed</span>
        </footer>
      </div>
    </div>
  )
}

export default function App() {
  return (
    <WorkspaceProvider>
      <Workspace />
    </WorkspaceProvider>
  )
}
