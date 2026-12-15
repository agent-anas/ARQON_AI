import {
  Activity,
  Atom,
  Database,
  FlaskConical,
  GitBranch,
  LayoutDashboard,
  ScanEye,
  Settings2,
  type LucideIcon,
} from 'lucide-react'

export interface NavigationItem {
  label: string
  to: string
  icon: LucideIcon
  availability: 'available' | 'unavailable'
}

export const navigationItems: NavigationItem[] = [
  { label: 'Dashboard', to: '/dashboard', icon: LayoutDashboard, availability: 'available' },
  { label: 'Datasets', to: '/datasets', icon: Database, availability: 'available' },
  { label: 'Monitoring', to: '/monitoring', icon: Activity, availability: 'available' },
  { label: 'AEI recommendations', to: '/recommendations', icon: Atom, availability: 'available' },
  { label: 'Experiment history', to: '/experiments', icon: FlaskConical, availability: 'unavailable' },
  { label: 'Model registry', to: '/models', icon: GitBranch, availability: 'unavailable' },
  { label: 'Explainability', to: '/explainability', icon: ScanEye, availability: 'unavailable' },
  { label: 'Settings', to: '/settings', icon: Settings2, availability: 'available' },
]
