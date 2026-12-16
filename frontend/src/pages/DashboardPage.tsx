import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { motion } from 'framer-motion'
import {
  ArrowUpRight,
  Atom,
  Check,
  ChevronRight,
  CircleHelp,
  Database,
  FlaskConical,
  Gauge,
  Radio,
  ShieldCheck,
  Sparkles,
} from 'lucide-react'
import { NeuralNetwork } from '../components/NeuralNetwork'
import { Reactor } from '../components/Reactor'
import { useWorkspace } from '../context/useWorkspace'
import { getApiHealth } from '../services/api'
import type { ApiHealth } from '../types/api'

export function DashboardPage() {
  const {
    datasets,
    datasetsError,
    datasetsHasMore,
    datasetsLoading,
    selectedDataset,
  } = useWorkspace()
  const [health, setHealth] = useState<ApiHealth | null>(null)
  const [healthChecked, setHealthChecked] = useState(false)

  useEffect(() => {
    let active = true
    getApiHealth()
      .then((response) => active && setHealth(response))
      .catch(() => active && setHealth(null))
      .finally(() => active && setHealthChecked(true))
    return () => {
      active = false
    }
  }, [])

  const online = health?.status === 'running'
  const metrics = [
    {
      label: 'API connectivity',
      value: !healthChecked ? 'Checking' : online ? 'Online' : 'Offline',
      footnote: online ? `Version ${health.version}` : 'Health endpoint unavailable',
      icon: Radio,
      tone: online ? 'mint' : 'rose',
      pulse: online,
    },
    {
      label: 'Experiment history',
      value: 'Not connected',
      footnote: 'No history listing endpoint',
      icon: FlaskConical,
      tone: 'violet',
      pulse: false,
    },
    {
      label: 'Dataset catalog',
      value: datasetsLoading
        ? 'Loading'
        : datasetsError
          ? 'Unavailable'
          : `${datasets.length}${datasetsHasMore ? '+' : ''} loaded`,
      footnote: selectedDataset
        ? `Active: ${selectedDataset.original_filename}`
        : 'No active dataset selected',
      icon: Database,
      tone: datasetsError ? 'rose' : 'blue',
      pulse: false,
    },
    {
      label: 'AEI recommendations',
      value: !healthChecked ? 'Checking' : online ? 'Available' : 'API offline',
      footnote: 'Python-controlled ranking endpoint',
      icon: Atom,
      tone: 'amber',
      pulse: false,
    },
  ]

  return (
    <div className="page-content dashboard-page">
      <motion.section
        className="welcome-row"
        initial={{ opacity: 0, y: 8 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.35 }}
      >
        <div>
          <div className="eyebrow"><span className="eyebrow-line" /> INTELLIGENCE WORKSPACE</div>
          <h1>Good to see you, <span>Researcher</span></h1>
          <p>One place to explore your data, monitor models, and prioritize the next experiment.</p>
        </div>
        <div className="welcome-date">
          <span className="live-date-dot" />
          <span>LIVE SYSTEM OVERVIEW</span>
        </div>
      </motion.section>

      <section className="hero-panel">
        <div className="hero-grid" />
        <div className="hero-copy">
          <div className="hero-kicker"><Sparkles size={14} /> ADAPTIVE INTELLIGENCE, GROUNDED IN EVIDENCE</div>
          <h2>Make the next<br /><span>experiment count.</span></h2>
          <p>ARQON AI connects your data workflow to transparent experiment recommendations. Your models stay in control; evidence guides what to try next.</p>
          <div className="hero-actions">
            <Link to="/recommendations" className="button button-primary">
              Explore recommendations <ArrowUpRight size={16} />
            </Link>
            <Link to="/datasets" className="button button-secondary">
              Add a dataset <ChevronRight size={16} />
            </Link>
          </div>
          <div className="hero-assurance">
            <span><Check size={13} /> Python-ranked</span>
            <span><Check size={13} /> No training triggered</span>
            <span><Check size={13} /> Evidence first</span>
          </div>
        </div>
        <div className="hero-reactor">
          <div className="reactor-halo reactor-halo--outer" />
          <div className="reactor-halo reactor-halo--inner" />
          <Reactor />
          <div className="reactor-label reactor-label--top">
            <span /> AEI CORE <small>{!healthChecked ? 'CHECKING' : online ? 'API ONLINE' : 'API OFFLINE'}</small>
          </div>
          <div className="reactor-label reactor-label--bottom"><span className="reactor-label-line" /> EXPERIMENT MEMORY</div>
          <div className="reactor-coordinate">AQ / 01</div>
        </div>
        <div className="hero-orbit-caption">AUTONOMOUS<br />EXPERIMENT INTELLIGENCE</div>
      </section>

      <section className="metrics-grid" aria-label="Workspace status">
        {metrics.map(({ label, value, footnote, icon: Icon, tone, pulse }, index) => (
          <motion.article
            className="metric-card"
            key={label}
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: index * 0.06, duration: 0.28 }}
          >
            <div className={`metric-icon metric-icon--${tone}`}><Icon size={17} /></div>
            <div className="metric-label">{label}</div>
            <div className={`metric-value${pulse ? ' metric-value--online' : ''}`}>{value}</div>
            <div className="metric-footnote">
              {pulse && <span className="metric-pulse" />}
              {footnote}
            </div>
          </motion.article>
        ))}
      </section>

      <section className="dashboard-lower-grid">
        <article className="panel activity-panel">
          <div className="panel-heading">
            <div>
              <span className="panel-overline">WORKSPACE ACTIVITY</span>
              <h3>Recent activity</h3>
            </div>
            <span className="panel-tag"><CircleHelp size={13} /> Live data only</span>
          </div>
          <div className="empty-activity">
            <div className="empty-activity-icon"><FlaskConical size={18} /></div>
            <strong>No activity feed available</strong>
            <p>The backend does not currently expose an experiment or activity listing endpoint. Nothing is being simulated here.</p>
            <Link to="/recommendations">Request recommendations <ArrowUpRight size={14} /></Link>
          </div>
        </article>
        <article className="panel network-panel">
          <div className="panel-heading">
            <div>
              <span className="panel-overline">SYSTEM TOPOLOGY</span>
              <h3>Evidence pipeline</h3>
            </div>
            <span className="tiny-status"><span /> ARCHITECTURE</span>
          </div>
          <NeuralNetwork />
          <div className="network-footer">
            <div><ShieldCheck size={15} /><span>Ranking authority</span><strong>Python</strong></div>
            <div><Gauge size={15} /><span>Explanation layer</span><strong>ARCHIVE</strong></div>
          </div>
        </article>
      </section>

      <div className="dashboard-note">
        <span className="note-icon"><ShieldCheck size={15} /></span>
        <p><strong>Designed for reliable research.</strong> The dashboard only displays values returned by connected backend services; unavailable data is clearly identified.</p>
        <span className="note-version">{health?.project ?? 'ARQON AI'} <i /> {health?.version ?? 'API status'}</span>
      </div>
    </div>
  )
}
