import { Link, useLocation } from 'react-router-dom'
import { ArrowLeft, CircleOff, Settings2 } from 'lucide-react'

const unavailable: Record<string, { title: string; description: string }> = {
  '/experiments': {
    title: 'Experiment history',
    description: 'The current backend does not expose a public endpoint for browsing experiment history. History is queried internally by the AEI recommendation API.',
  },
  '/models': {
    title: 'Model registry',
    description: 'No public model registry endpoint is registered in the current backend. This view will remain empty rather than imply unverified model state.',
  },
  '/explainability': {
    title: 'Explainability',
    description: 'The backend contains explainability logic but does not currently expose a public API route for it.',
  },
}

export function UnavailablePage() {
  const { pathname } = useLocation()
  const info = unavailable[pathname] ?? {
    title: 'Workspace settings',
    description: 'API connection settings are supplied through frontend environment variables. No user or account settings endpoint is available.',
  }

  return (
    <div className="page-content unavailable-page">
      <div className="panel unavailable-panel">
        <div className="unavailable-icon"><CircleOff size={23} /></div>
        <span className="panel-overline">NOT CONNECTED</span>
        <h1>{info.title}</h1>
        <p>{info.description}</p>
        {pathname === '/settings' && (
          <div className="settings-api-card">
            <Settings2 size={17} />
            <div><strong>API base URL</strong><span>{import.meta.env.VITE_API_BASE_URL ?? '/api/v1 (same-origin proxy)'}</span></div>
          </div>
        )}
        <Link to="/dashboard" className="button button-secondary"><ArrowLeft size={15} /> Back to overview</Link>
      </div>
    </div>
  )
}
