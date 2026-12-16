import { useEffect, useState } from 'react'
import { motion } from 'framer-motion'
import {
  Activity,
  AlertCircle,
  BarChart3,
  CheckCircle2,
  CircleHelp,
  Database,
  Gauge,
  LoaderCircle,
  RefreshCw,
  ShieldAlert,
} from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { useWorkspace } from '../context/useWorkspace'
import { createMonitoringReport, getApiErrorMessage, getMonitoringHealth, monitorDrift, monitorPerformance } from '../services/api'
import type { TabularRecord, TaskType } from '../types/api'

const referenceExample = JSON.stringify(
  [{ feature_a: 12, feature_b: 0.5 }, { feature_a: 13, feature_b: 0.6 }, { feature_a: 11, feature_b: 0.4 }],
  null,
  2,
)
const currentExample = JSON.stringify(
  [{ feature_a: 12, feature_b: 0.5 }, { feature_a: 13, feature_b: 0.6 }, { feature_a: 11, feature_b: 0.4 }],
  null,
  2,
)

function isScalar(value: unknown): value is string | number | boolean | null {
  return value === null
    || typeof value === 'string'
    || typeof value === 'boolean'
    || typeof value === 'number' && Number.isFinite(value)
}

function isTabularRecord(value: unknown): value is TabularRecord {
  return value !== null
    && typeof value === 'object'
    && !Array.isArray(value)
    && Object.values(value).every(isScalar)
}

function parseRecords(value: string): TabularRecord[] {
  const parsed: unknown = JSON.parse(value)
  if (!Array.isArray(parsed) || parsed.length === 0 || !parsed.every(isTabularRecord)) {
    throw new Error('Provide a non-empty JSON array of records.')
  }
  return parsed
}

function parseValues(value: string): Array<string | number | boolean | null> {
  const parsed: unknown = JSON.parse(value)
  if (!Array.isArray(parsed) || parsed.length === 0 || !parsed.every(isScalar)) {
    throw new Error('Provide a non-empty JSON array of scalar values.')
  }
  return parsed
}

export function MonitoringPage() {
  const { selectedDataset, selectedDatasetId, monitoring, updateMonitoring } = useWorkspace()
  const { tab, taskType, drift, performance, report } = monitoring
  const [reference, setReference] = useState(referenceExample)
  const [current, setCurrent] = useState(currentExample)
  const [yTrue, setYTrue] = useState('[1, 0, 1, 1]')
  const [yPred, setYPred] = useState('[1, 0, 0, 1]')
  const [engine, setEngine] = useState('')
  const [monitoringOnline, setMonitoringOnline] = useState<boolean | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const setTab = (value: typeof tab) => updateMonitoring({ tab: value })
  const setTaskType = (value: TaskType) => updateMonitoring({ taskType: value })

  useEffect(() => {
    let active = true
    getMonitoringHealth()
      .then((health) => {
        if (!active) return
        setEngine(`${health.drift_engine} / ${health.performance_engine}`)
        setMonitoringOnline(health.status === 'available')
      })
      .catch(() => {
        if (!active) return
        setEngine('Monitoring service health unavailable')
        setMonitoringOnline(false)
      })
    return () => { active = false }
  }, [])

  async function runMonitor() {
    setError('')
    setLoading(true)
    try {
      if (tab === 'drift') {
        const result = await monitorDrift({
          reference_data: { records: parseRecords(reference) },
          current_data: { records: parseRecords(current) },
        })
        updateMonitoring({ drift: result })
      } else if (tab === 'performance') {
        const result = await monitorPerformance({
          y_true: parseValues(yTrue),
          y_pred: parseValues(yPred),
          task_type: taskType,
        })
        updateMonitoring({ performance: result })
      } else {
        const result = await createMonitoringReport({
          reference_data: { records: parseRecords(reference) },
          current_data: { records: parseRecords(current) },
          y_true: parseValues(yTrue),
          y_pred: parseValues(yPred),
          task_type: taskType,
        })
        updateMonitoring({ report: result })
      }
    } catch (requestError) {
      setError(requestError instanceof SyntaxError || requestError instanceof Error && !('response' in requestError)
        ? requestError.message
        : getApiErrorMessage(requestError))
    } finally {
      setLoading(false)
    }
  }

  const driftChart = drift
    ? Object.entries(drift.feature_drift).map(([feature, result]) => ({
        feature,
        p_value: result.p_value,
        threshold: result.threshold,
      }))
    : []

  return (
    <div className="page-content">
      <motion.section className="page-intro" initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }}>
        <div>
          <div className="eyebrow"><span className="eyebrow-line" /> MODEL OBSERVABILITY</div>
          <h1>Monitoring</h1>
          <p>Evaluate feature drift or compare predictions with observed outcomes using the existing monitoring API.</p>
        </div>
        <div className="page-intro-icon page-intro-icon--mint"><Activity size={22} /></div>
      </motion.section>

      <div className="workspace-context-note" role="status">
        <Database size={15} />
        {selectedDatasetId === null
          ? <span>No active dataset is selected.</span>
          : <span>Active dataset: <strong>{selectedDataset?.original_filename ?? `#${selectedDatasetId}`}</strong></span>}
        <small>The monitoring API currently accepts submitted snapshots and does not accept a dataset ID.</small>
      </div>

      <div className="monitoring-layout">
        <section className="panel monitor-workspace">
          <div className="monitor-tabs" role="tablist" aria-label="Monitoring mode">
            <button className={tab === 'drift' ? 'monitor-tab monitor-tab--active' : 'monitor-tab'} onClick={() => setTab('drift')} role="tab" aria-selected={tab === 'drift'} type="button">
              <RefreshCw size={15} /> Feature drift
            </button>
            <button className={tab === 'performance' ? 'monitor-tab monitor-tab--active' : 'monitor-tab'} onClick={() => setTab('performance')} role="tab" aria-selected={tab === 'performance'} type="button">
              <Gauge size={15} /> Performance
            </button>
            <button className={tab === 'report' ? 'monitor-tab monitor-tab--active' : 'monitor-tab'} onClick={() => setTab('report')} role="tab" aria-selected={tab === 'report'} type="button">
              <BarChart3 size={15} /> Combined report
            </button>
          </div>

          {tab === 'drift' || tab === 'report' ? (
            <div className="monitor-form">
              <div className="form-section-intro">
                <div><h3>{tab === 'report' ? 'Generate a monitoring report' : 'Compare data snapshots'}</h3><p>Provide two bounded JSON record sets with matching feature names.</p></div>
                <span className="field-limit">Max 2,000 rows · 50 features</span>
              </div>
              <div className="code-input-grid">
                <label className="field-group">
                  <span>Reference data <small>BASELINE</small></span>
                  <textarea className="code-input" value={reference} onChange={(event) => setReference(event.target.value)} spellCheck={false} rows={10} />
                </label>
                <label className="field-group">
                  <span>Current data <small>OBSERVED</small></span>
                  <textarea className="code-input" value={current} onChange={(event) => setCurrent(event.target.value)} spellCheck={false} rows={10} />
                </label>
              </div>
              {tab === 'report' && (
                <>
                  <div className="form-section-intro report-input-heading">
                    <div><h3>Performance evidence</h3><p>Supply aligned labels and predictions for optional metrics.</p></div>
                  </div>
                  <label className="field-group compact-field report-task">
                    <span>Task type</span>
                    <select value={taskType} onChange={(event) => setTaskType(event.target.value as TaskType)}>
                      <option value="classification">Classification</option>
                      <option value="regression">Regression</option>
                    </select>
                  </label>
                  <div className="code-input-grid report-labels">
                    <label className="field-group"><span>Observed labels <small>Y TRUE</small></span><textarea className="code-input" value={yTrue} onChange={(event) => setYTrue(event.target.value)} rows={4} /></label>
                    <label className="field-group"><span>Predictions <small>Y PRED</small></span><textarea className="code-input" value={yPred} onChange={(event) => setYPred(event.target.value)} rows={4} /></label>
                  </div>
                </>
              )}
              <div className="monitor-disclaimer"><CircleHelp size={14} /> Example values are editable placeholders; replace them with your monitoring inputs.</div>
              <button className="button button-primary" onClick={() => void runMonitor()} disabled={loading} type="button">
                {loading ? <LoaderCircle className="spin" size={16} /> : <Activity size={16} />}
                {loading ? 'Analyzing...' : tab === 'report' ? 'Generate monitoring report' : 'Run drift analysis'}
              </button>
            </div>
          ) : (
            <div className="monitor-form">
              <div className="form-section-intro">
                <div><h3>Evaluate prediction performance</h3><p>Send aligned true labels and predictions to the backend metrics service.</p></div>
              </div>
              <label className="field-group compact-field">
                <span>Task type</span>
                <select value={taskType} onChange={(event) => setTaskType(event.target.value as TaskType)}>
                  <option value="classification">Classification</option>
                  <option value="regression">Regression</option>
                </select>
              </label>
              <div className="code-input-grid">
                <label className="field-group">
                  <span>Observed labels <small>Y TRUE</small></span>
                  <textarea className="code-input" value={yTrue} onChange={(event) => setYTrue(event.target.value)} spellCheck={false} rows={7} />
                </label>
                <label className="field-group">
                  <span>Model predictions <small>Y PRED</small></span>
                  <textarea className="code-input" value={yPred} onChange={(event) => setYPred(event.target.value)} spellCheck={false} rows={7} />
                </label>
              </div>
              <button className="button button-primary" onClick={() => void runMonitor()} disabled={loading} type="button">
                {loading ? <LoaderCircle className="spin" size={16} /> : <BarChart3 size={16} />}
                {loading ? 'Evaluating...' : 'Evaluate performance'}
              </button>
            </div>
          )}
          {error && <div className="inline-alert inline-alert--error" role="alert"><AlertCircle size={16} />{error}</div>}
        </section>

        <aside className="panel monitor-aside">
          <div className="panel-heading">
            <div><span className="panel-overline">MONITORING SERVICE</span><h3>Signal status</h3></div>
            <span className={`status-pill ${monitoringOnline ? 'status-pill--success' : 'status-pill--muted'}`}>
              <span /> {monitoringOnline === null ? 'Checking' : monitoringOnline ? 'Available' : 'Unavailable'}
            </span>
          </div>
          <div className="signal-graphic"><div><Activity size={26} /></div><i /><i /><i /></div>
          <div className="monitor-engine-label">ACTIVE ENGINES</div>
          <strong className="monitor-engine">{engine || 'Checking monitoring health...'}</strong>
          <div className="monitor-safety-note">
            <ShieldAlert size={16} />
            <p>Drift indicates a data-distribution difference. It is not, by itself, evidence of model performance degradation.</p>
          </div>
        </aside>
      </div>

      {tab === 'drift' && drift && (
        <section className="panel monitoring-result">
          <div className="panel-heading">
            <div><span className="panel-overline">LATEST RESPONSE</span><h3>Drift analysis</h3></div>
            <span className={`status-pill ${drift.dataset_drift ? 'status-pill--warning' : 'status-pill--success'}`}>
              <span /> {drift.dataset_drift ? 'Drift detected' : 'No drift detected'}
            </span>
          </div>
          <div className="result-stat-grid">
            <div><span>Drift share</span><strong>{(drift.drift_share * 100).toFixed(1)}%</strong></div>
            <div><span>Drifted features</span><strong>{drift.drifted_features.length} <small>/ {drift.total_features}</small></strong></div>
            <div><span>Engine</span><strong className="engine-stat">{drift.monitoring_engine}</strong></div>
          </div>
          <div className="chart-container">
            <div className="chart-heading"><div><h4>Feature test p-values</h4><p>Lower p-values indicate stronger evidence against the no-drift hypothesis.</p></div></div>
            <ResponsiveContainer width="100%" height={240}>
              <BarChart data={driftChart} layout="vertical" margin={{ left: 16, right: 24, top: 8, bottom: 8 }}>
                <CartesianGrid stroke="#202a39" horizontal={false} />
                <XAxis type="number" domain={[0, 1]} tick={{ fill: '#8b98a9', fontSize: 11 }} axisLine={false} tickLine={false} />
                <YAxis type="category" dataKey="feature" width={100} tick={{ fill: '#b5c0ce', fontSize: 11 }} axisLine={false} tickLine={false} />
                <Tooltip contentStyle={{ background: '#111a27', border: '1px solid #29374a', borderRadius: 8, color: '#edf2f7' }} />
                <Bar dataKey="p_value" name="p-value" fill="#63d9ca" radius={[0, 5, 5, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="result-footnote"><CheckCircle2 size={14} /> Response data is from the monitoring endpoint. No model or MLflow records were modified.</div>
        </section>
      )}

      {tab === 'performance' && performance && (
        <section className="panel monitoring-result">
          <div className="panel-heading">
            <div><span className="panel-overline">LATEST RESPONSE</span><h3>{performance.task_type} metrics</h3></div>
            <span className="status-pill status-pill--success"><span /> Evaluated</span>
          </div>
          <div className="result-stat-grid performance-stat-grid">
            {Object.entries(performance.metrics).map(([metric, value]) => (
              <div key={metric}><span>{metric.replaceAll('_', ' ')}</span><strong>{value == null ? 'Unavailable' : value.toFixed(4)}</strong></div>
            ))}
          </div>
          <div className="result-footnote"><CheckCircle2 size={14} /> Metrics are calculated from the submitted labels and predictions.</div>
        </section>
      )}
      {tab === 'report' && report && (
        <section className="panel monitoring-result">
          <div className="panel-heading">
            <div><span className="panel-overline">LATEST RESPONSE</span><h3>Combined monitoring report</h3></div>
            <span className={`status-pill ${report.drift.dataset_drift ? 'status-pill--warning' : 'status-pill--success'}`}>
              <span /> {report.drift.dataset_drift ? 'Drift detected' : 'No drift detected'}
            </span>
          </div>
          <div className="result-stat-grid">
            <div><span>Feature drift share</span><strong>{(report.drift.drift_share * 100).toFixed(1)}%</strong></div>
            <div><span>Performance</span><strong>{report.performance_available ? 'Available' : 'Unavailable'}</strong></div>
            <div><span>Baseline comparison</span><strong className="engine-stat">{report.baseline_comparison?.status ?? 'Not requested'}</strong></div>
          </div>
          {report.performance && (
            <div className="result-stat-grid performance-stat-grid">
              {Object.entries(report.performance.metrics).map(([metric, value]) => (
                <div key={metric}><span>{metric.replaceAll('_', ' ')}</span><strong>{value == null ? 'Unavailable' : value.toFixed(4)}</strong></div>
              ))}
            </div>
          )}
          {report.baseline_comparison && (
            <div className="monitor-safety-note">
              <ShieldAlert size={16} />
              <p>Baseline comparison reports current-minus-baseline differences only. Degradation assessed: no. {report.baseline_comparison.reason ?? ''}</p>
            </div>
          )}
          {report.warnings.map((warning) => <div className="table-disclaimer" key={warning}>{warning}</div>)}
          <div className="result-footnote"><CheckCircle2 size={14} /> Report generated at {new Date(report.timestamp).toLocaleString()}.</div>
        </section>
      )}
    </div>
  )
}
