import { useEffect, useState } from 'react'
import { Link, useLocation, useNavigate } from 'react-router-dom'
import { Bell, ChevronRight, Menu, Search } from 'lucide-react'
import { navigationItems } from '../config/navigation'
import { useWorkspace } from '../context/useWorkspace'
import { getApiHealth } from '../services/api'

interface TopbarProps {
  onMenuClick: () => void
}

const routeTitles: Record<string, string> = {
  '/dashboard': 'Overview',
  '/datasets': 'Data workspace',
  '/monitoring': 'Model monitoring',
  '/recommendations': 'Experiment intelligence',
  '/experiments': 'Experiment history',
  '/models': 'Model registry',
  '/explainability': 'Explainability',
  '/settings': 'Workspace settings',
}

export function Topbar({ onMenuClick }: TopbarProps) {
  const { pathname } = useLocation()
  const navigate = useNavigate()
  const { selectedDataset, selectedDatasetId } = useWorkspace()
  const [apiOnline, setApiOnline] = useState<boolean | null>(null)
  const [query, setQuery] = useState('')
  const [noticeOpen, setNoticeOpen] = useState(false)

  useEffect(() => {
    let active = true
    getApiHealth()
      .then(() => active && setApiOnline(true))
      .catch(() => active && setApiOnline(false))
    return () => {
      active = false
    }
  }, [])

  const searchResults = query.trim()
    ? navigationItems.filter((item) => item.label.toLowerCase().includes(query.trim().toLowerCase())).slice(0, 5)
    : []

  return (
    <header className="topbar">
      <div className="topbar-left">
        <button className="icon-button mobile-nav-button" onClick={onMenuClick} aria-label="Open navigation" type="button">
          <Menu size={19} />
        </button>
        <div className="breadcrumb">
          <span>ARQON AI</span>
          <ChevronRight size={14} />
          <strong>{routeTitles[pathname] ?? (pathname.startsWith('/datasets/') ? 'Dataset details' : 'Workspace')}</strong>
        </div>
      </div>
      <div className="topbar-actions">
        {selectedDatasetId !== null && (
          <Link
            className="topbar-dataset-context"
            to={`/datasets/${selectedDatasetId}`}
            title="Open the active dataset"
            aria-label={`Active dataset: ${selectedDataset?.original_filename ?? `Dataset ${selectedDatasetId}`}`}
          >
            <span>DATA</span>
            {selectedDataset?.original_filename ?? `#${selectedDatasetId}`}
          </Link>
        )}
        <div className="search-wrap">
          <label className="search-field">
            <Search size={16} />
            <input
              type="search"
              placeholder="Search workspace"
              aria-label="Search workspace"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === 'Enter' && searchResults[0]) {
                  navigate(searchResults[0].to)
                  setQuery('')
                }
                if (event.key === 'Escape') setQuery('')
              }}
            />
            <kbd>↵</kbd>
          </label>
          {searchResults.length > 0 && (
            <div className="search-results" role="listbox" aria-label="Navigation results">
              {searchResults.map((item) => (
                <button
                  key={item.to}
                  role="option"
                  aria-selected="false"
                  onClick={() => {
                    navigate(item.to)
                    setQuery('')
                  }}
                  type="button"
                >
                  <item.icon size={14} />
                  <span>{item.label}</span>
                  {item.availability === 'unavailable' && <small>Unavailable</small>}
                </button>
              ))}
            </div>
          )}
        </div>
        <div className={`connection-indicator${apiOnline === false ? ' connection-indicator--offline' : ''}`} role="status">
          <span className="connection-dot" />
          <span>{apiOnline === null ? 'Connecting' : apiOnline ? 'API connected' : 'API offline'}</span>
        </div>
        <button className="icon-button notification-button" aria-label="Notifications" aria-expanded={noticeOpen} onClick={() => setNoticeOpen((open) => !open)} type="button">
          <Bell size={18} />
        </button>
        {noticeOpen && (
          <div className="notification-popover" role="status">
            <strong>No notification feed</strong>
            <span>Notifications are not available from the current backend.</span>
          </div>
        )}
        <div className="user-avatar" aria-label="User profile">A</div>
      </div>
    </header>
  )
}
