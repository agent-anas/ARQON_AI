import { NavLink } from 'react-router-dom'
import { ChevronLeft, Command, X } from 'lucide-react'
import { navigationItems } from '../config/navigation'

interface SidebarProps {
  collapsed: boolean
  onToggleCollapsed: () => void
  mobileOpen: boolean
  onClose: () => void
}

export function Sidebar({ collapsed, onToggleCollapsed, mobileOpen, onClose }: SidebarProps) {
  return (
    <>
      {mobileOpen && (
        <button
          aria-label="Close navigation overlay"
          className="sidebar-backdrop"
          onClick={onClose}
          type="button"
        />
      )}
      <aside className={`sidebar${collapsed ? ' sidebar--collapsed' : ''}${mobileOpen ? ' sidebar--open' : ''}`}>
        <div className="brand-lockup">
          <div className="brand-mark" aria-hidden="true">
            <span />
          </div>
          {!collapsed && (
            <div className="brand-copy">
              <span className="brand-name">ARQON<span>AI</span></span>
              <span className="brand-caption">INTELLIGENCE SYSTEMS</span>
            </div>
          )}
          <button
            className="icon-button sidebar-mobile-close"
            aria-label="Close navigation"
            onClick={onClose}
            type="button"
          >
            <X size={18} />
          </button>
        </div>

        <div className="workspace-switcher">
          <div className="workspace-avatar"><Command size={15} /></div>
          {!collapsed && (
            <>
              <div className="workspace-copy">
                <span>Workspace</span>
                <strong>Research lab</strong>
              </div>
              <ChevronLeft size={15} className="workspace-chevron" />
            </>
          )}
        </div>

        <div className="nav-section-label">{!collapsed && 'WORKSPACE'}</div>
        <nav className="primary-nav" aria-label="Primary navigation">
          {navigationItems.map(({ label, to, icon: Icon, availability }) => (
            <NavLink
              key={to}
              to={to}
              aria-label={label}
              title={collapsed ? label : undefined}
              onClick={onClose}
              className={({ isActive }) => `nav-link${isActive ? ' nav-link--active' : ''}`}
            >
              <Icon size={18} strokeWidth={1.8} />
              {!collapsed && <span>{label}</span>}
              {!collapsed && availability === 'unavailable' && (
                <span className="nav-soon">Unavailable</span>
              )}
            </NavLink>
          ))}
        </nav>

        <div className="sidebar-bottom">
          {!collapsed && (
            <div className="sidebar-help">
              <span className="help-pulse" />
              <div>
                <strong>Research workspace</strong>
                <span>Connected features only</span>
              </div>
            </div>
          )}
          <button
            className="collapse-button"
            onClick={onToggleCollapsed}
            type="button"
            aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          >
            <ChevronLeft className={collapsed ? 'chevron-flipped' : ''} size={16} />
            {!collapsed && <span>Collapse menu</span>}
          </button>
        </div>
      </aside>
    </>
  )
}
