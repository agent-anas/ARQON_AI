import { useState } from 'react'
import type { FormEvent } from 'react'
import { motion } from 'framer-motion'
import { AlertCircle, ArrowDown, ArrowUp, Atom, CheckCircle2, CircleHelp, Database, LoaderCircle, ShieldCheck, Sparkles } from 'lucide-react'
import { useWorkspace } from '../context/useWorkspace'
import { getApiErrorMessage, getRecommendations } from '../services/api'
import type { TaskType } from '../types/api'

const metricChoices: Record<TaskType, string[]> = {
  classification: ['accuracy', 'f1_weighted', 'precision_weighted', 'recall_weighted', 'precision', 'recall', 'f1_score'],
  regression: ['r2', 'mae', 'rmse'],
}

export function RecommendationsPage() {
  const {
    selectedDataset,
    selectedDatasetId,
    recommendations,
    updateRecommendationConfiguration,
    setRecommendationResult,
  } = useWorkspace()
  const {
    taskType,
    objectiveMetric,
    datasetSignature: signature,
    exactDatasetMatching: exactMatch,
    resultCount,
    explanations,
    result,
  } = recommendations
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  function changeTask(value: TaskType) {
    updateRecommendationConfiguration({
      taskType: value,
      objectiveMetric: value === 'classification' ? 'accuracy' : 'r2',
    })
  }

  async function requestRecommendations(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setError('')
    setLoading(true)
    const requestConfiguration = {
      taskType,
      objectiveMetric,
      datasetSignature: signature,
      exactDatasetMatching: exactMatch,
      resultCount,
      explanations,
    }
    try {
      const response = await getRecommendations({
        task_type: taskType,
        objective_metric: objectiveMetric,
        ...(signature.trim() ? { dataset_signature: signature.trim() } : {}),
        exact_dataset_matching: exactMatch,
        result_count: resultCount,
        ranking_policy: 'aei-pareto-v1',
        explanation_enabled: explanations,
      })
      setRecommendationResult(response, requestConfiguration)
    } catch (requestError) {
      setError(getApiErrorMessage(requestError))
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="page-content">
      <motion.section className="page-intro" initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }}>
        <div>
          <div className="eyebrow"><span className="eyebrow-line" /> ADAPTIVE EXPERIMENT INTELLIGENCE</div>
          <h1>Prioritize what to try next.</h1>
          <p>Use historical training-CV evidence to rank experiments. ARCHIVE explains recommendations; it never changes their scores or order.</p>
        </div>
        <div className="page-intro-icon page-intro-icon--violet"><Atom size={22} /></div>
      </motion.section>

      <div className="workspace-context-note" role="status">
        <Database size={15} />
        {selectedDatasetId === null
          ? <span>No active dataset is selected.</span>
          : <span>Active dataset: <strong>{selectedDataset?.original_filename ?? `#${selectedDatasetId}`}</strong></span>}
        <small>AEI uses the optional dataset signature below; the recommendation API does not accept a dataset ID.</small>
      </div>

      <div className="recommendation-layout">
        <form className="panel recommendation-form" onSubmit={(event) => void requestRecommendations(event)}>
          <div className="panel-heading">
            <div><span className="panel-overline">REQUEST CONFIGURATION</span><h3>Recommendation criteria</h3></div>
            <span className="policy-chip">AEI / PARETO V1</span>
          </div>
          <label className="field-group">
            <span>Task type</span>
            <div className="segmented-control">
              <button className={taskType === 'classification' ? 'segment-option segment-option--active' : 'segment-option'} onClick={() => changeTask('classification')} type="button">Classification</button>
              <button className={taskType === 'regression' ? 'segment-option segment-option--active' : 'segment-option'} onClick={() => changeTask('regression')} type="button">Regression</button>
            </div>
          </label>
          <label className="field-group">
            <span>Objective metric</span>
            <select value={objectiveMetric} onChange={(event) => updateRecommendationConfiguration({ objectiveMetric: event.target.value })}>
              {metricChoices[taskType].map((metric) => <option value={metric} key={metric}>{metric}</option>)}
            </select>
            <small className="field-help">Only task-compatible metrics are selectable.</small>
          </label>
          <label className="field-group">
            <span>Dataset signature <small>OPTIONAL</small></span>
            <input value={signature} onChange={(event) => updateRecommendationConfiguration({ datasetSignature: event.target.value })} placeholder="e.g. churn-data-v2" maxLength={256} />
            <small className="field-help">Use a safe identifier, not a path or URI.</small>
          </label>
          <label className={`toggle-row${exactMatch ? ' toggle-row--active' : ''}`}>
            <div><strong>Exact dataset matching</strong><span>Only use history with this signature.</span></div>
            <input type="checkbox" checked={exactMatch} onChange={(event) => updateRecommendationConfiguration({ exactDatasetMatching: event.target.checked })} />
            <span className="toggle-switch" aria-hidden="true" />
          </label>
          {exactMatch && !signature.trim() && <div className="inline-alert inline-alert--info"><CircleHelp size={15} /> Add a dataset signature to enable exact matching.</div>}
          <div className="form-two-column">
            <label className="field-group">
              <span>Maximum results</span>
              <input type="number" min={1} max={50} value={resultCount} onChange={(event) => updateRecommendationConfiguration({ resultCount: Math.max(1, Math.min(50, Number(event.target.value) || 1)) })} />
            </label>
            <label className={`toggle-row explanation-toggle${explanations ? ' toggle-row--active' : ''}`}>
              <div><strong>ARCHIVE explanations</strong><span>Generate narrative context.</span></div>
              <input type="checkbox" checked={explanations} onChange={(event) => updateRecommendationConfiguration({ explanations: event.target.checked })} />
              <span className="toggle-switch" aria-hidden="true" />
            </label>
          </div>
          <div className="form-divider" />
          <div className="architecture-note">
            <ShieldCheck size={16} />
            <p>Server-approved templates only. Ranking stays deterministic and Python-controlled. This request never starts training.</p>
          </div>
          <button
            className="button button-primary button-wide"
            disabled={loading || exactMatch && !signature.trim()}
            type="submit"
          >
            {loading ? <LoaderCircle className="spin" size={16} /> : <Sparkles size={16} />}
            {loading ? 'Retrieving evidence...' : 'Generate recommendations'}
          </button>
          {error && <div className="inline-alert inline-alert--error" role="alert"><AlertCircle size={16} />{error}</div>}
        </form>

        <section className="recommendation-results">
          {!result && (
            <div className="panel recommendation-placeholder">
              <div className="placeholder-illustration"><div><Atom size={28} /></div><i /><i /><i /></div>
              <span className="panel-overline">EVIDENCE-BASED PRIORITIZATION</span>
              <h3>Your recommendations<br />will appear here.</h3>
              <p>Submit a request to retrieve eligible MLflow history, apply the AEI ranking policy, and optionally generate explanations.</p>
              <div className="placeholder-checks">
                <span><CheckCircle2 size={14} /> Historical evidence is validated</span>
                <span><CheckCircle2 size={14} /> Cold-start is reported explicitly</span>
                <span><CheckCircle2 size={14} /> No training is started</span>
              </div>
            </div>
          )}

          {result && (
            <>
              <div className="panel result-summary">
                <div className="panel-heading">
                  <div><span className="panel-overline">RECOMMENDATION RESPONSE</span><h3>{result.cold_start ? 'Cold-start suggestions' : 'Historical candidates'}</h3></div>
                  <span className={`status-pill ${result.cold_start ? 'status-pill--warning' : 'status-pill--success'}`}><span /> {result.cold_start ? 'Cold start' : 'History available'}</span>
                </div>
                <div className="result-counts">
                  <div><strong>{result.historical_experiment_count}</strong><span>retrieved</span></div>
                  <div><strong>{result.eligible_experiment_count}</strong><span>eligible</span></div>
                  <div><strong>{result.excluded_experiment_count}</strong><span>excluded</span></div>
                  <div><strong>{result.recommendations.length}</strong><span>shown</span></div>
                </div>
                {result.explanation_summary && (
                  <div className="archive-summary"><Sparkles size={15} /><p>{result.explanation_summary}</p><small>ARCHIVE · {result.explanation_status}</small></div>
                )}
                <div className="result-metadata">
                  <span>Source: {result.data_source}</span>
                  <span>Policy: {result.ranking_policy_version}</span>
                  <span className="training-never"><CheckCircle2 size={13} /> Training not started</span>
                </div>
              </div>

              {result.recommendations.length === 0 && (
                <div className="panel empty-recommendations"><CircleHelp size={20} /><strong>No recommendations returned</strong><p>The API response contains no candidates for this request. No fallback candidates are invented by the frontend.</p></div>
              )}
              {result.recommendations.map((item, index) => (
                <article className="panel recommendation-card" key={item.run_id ?? item.template_id ?? `${item.model_name}-${index}`}>
                  <div className="recommendation-card-top">
                    <div className={`rank-badge${item.source === 'approved_template' ? ' rank-badge--template' : ''}`}>
                      {item.rank ? `#${item.rank}` : <Atom size={15} />}
                    </div>
                    <div className="recommendation-title">
                      <span className="model-source">{item.source === 'historical' ? 'HISTORICAL EXPERIMENT' : 'APPROVED COLD-START TEMPLATE'}</span>
                      <h3>{item.model_name}</h3>
                    </div>
                    <span className="pareto-tag">{item.pareto_front ? `PARETO FRONT ${item.pareto_front}` : 'UNRANKED'}</span>
                  </div>
                  <div className="recommendation-evidence">
                    <div>
                      <span>Training CV score</span>
                      <strong>{item.training_cv_score == null ? 'Not available' : item.training_cv_score.toLocaleString(undefined, { maximumFractionDigits: 5 })}</strong>
                    </div>
                    <div>
                      <span>Runtime evidence</span>
                      <strong>{item.runtime_seconds == null ? 'Not recorded' : `${item.runtime_seconds.toFixed(2)} sec`}</strong>
                    </div>
                    <div>
                      <span>Trials</span>
                      <strong>{item.trial_count ?? 'Not recorded'}</strong>
                    </div>
                    <div>
                      <span>Relative score</span>
                      <strong>{item.relative_score == null ? 'Unranked' : `${(item.relative_score * 100).toFixed(1)}%`}</strong>
                    </div>
                  </div>
                  <div className="score-semantics"><CircleHelp size={13} /> Relative Pareto rank is not a probability or performance guarantee.</div>
                  {item.archive_explanation && (
                    <div className="recommendation-explanation">
                      <div><Sparkles size={14} /><span>ARCHIVE EXPLANATION</span></div>
                      <p>{item.archive_explanation}</p>
                    </div>
                  )}
                  {item.missing_evidence.length > 0 && (
                    <div className="missing-evidence"><span>Evidence not recorded:</span> {item.missing_evidence.join(', ').replaceAll('_', ' ')}</div>
                  )}
                  <div className="recommendation-card-foot">
                    <span>{item.source === 'historical' ? `Run ${item.run_id}` : `Template ${item.template_id}`}</span>
                    {item.objective_direction === 'maximize' ? <ArrowUp size={13} /> : <ArrowDown size={13} />}
                    <span>{item.objective_metric}</span>
                  </div>
                </article>
              ))}
            </>
          )}
        </section>
      </div>
    </div>
  )
}
