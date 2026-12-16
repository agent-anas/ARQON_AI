import { useEffect } from 'react'
import { motion } from 'framer-motion'
import {
  AlertCircle,
  ArrowLeft,
  CheckCircle2,
  ChevronRight,
  Database,
  FileSpreadsheet,
  LoaderCircle,
} from 'lucide-react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { useWorkspace } from '../context/useWorkspace'

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

export function DatasetDetailPage() {
  const { datasetId: datasetIdParam } = useParams()
  const navigate = useNavigate()
  const {
    datasets,
    datasetsLoading: catalogLoading,
    datasetsError: catalogError,
    datasetsHasMore: catalogHasMore,
    loadMoreDatasets,
    selectDataset,
    selectedDatasetId,
    selectedDatasetProfile,
    selectedDatasetProfileError,
  } = useWorkspace()
  const parsedDatasetId = datasetIdParam && /^\d+$/.test(datasetIdParam)
    ? Number(datasetIdParam)
    : null
  const validDatasetId = parsedDatasetId !== null
    && Number.isSafeInteger(parsedDatasetId)
    && parsedDatasetId > 0

  useEffect(() => {
    if (validDatasetId && parsedDatasetId !== null) {
      selectDataset(parsedDatasetId)
    }
  }, [parsedDatasetId, selectDataset, validDatasetId])

  const profile = selectedDatasetId === parsedDatasetId
    ? selectedDatasetProfile
    : null
  const profileError = !validDatasetId
    ? 'A valid dataset ID is required to view dataset details.'
    : selectedDatasetProfileError
  const profileLoading = validDatasetId && !profile && !profileError
  const columns = profile ? Object.entries(profile.profiling.columns) : []
  const currentDatasetId = validDatasetId ? String(parsedDatasetId) : ''
  const selectedDatasetInCatalog = datasets.some(
    (dataset) => dataset.id === parsedDatasetId,
  )

  return (
    <div className="page-content">
      <div className="dataset-detail-navigation">
        <Link className="button button-secondary" to="/datasets">
          <ArrowLeft size={15} /> Back to Datasets
        </Link>
        <nav className="dataset-breadcrumb" aria-label="Breadcrumb">
          <ol>
            <li><Link to="/dashboard">Dashboard</Link></li>
            <li aria-hidden="true"><ChevronRight size={13} /></li>
            <li><Link to="/datasets">Datasets</Link></li>
            <li aria-hidden="true"><ChevronRight size={13} /></li>
            <li aria-current="page">Dataset Details</li>
          </ol>
        </nav>
      </div>

      <motion.section className="page-intro" initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }}>
        <div>
          <div className="eyebrow"><span className="eyebrow-line" /> DATA WORKSPACE</div>
          <h1>{profile?.original_filename ?? 'Dataset details'}</h1>
          <p>Inspect persisted metadata, data quality, and column-level statistics.</p>
        </div>
        <div className="page-intro-icon"><Database size={22} /></div>
      </motion.section>

      <div className="dataset-detail-toolbar">
        <div className="dataset-switcher">
          <label htmlFor="dataset-switcher">Switch dataset</label>
          <select
            id="dataset-switcher"
            value={currentDatasetId}
            onChange={(event) => {
              if (event.target.value) {
                const nextDatasetId = Number(event.target.value)
                selectDataset(nextDatasetId)
                navigate(`/datasets/${nextDatasetId}`)
              }
            }}
          >
            {!currentDatasetId && <option value="">Choose a dataset</option>}
            {currentDatasetId && !selectedDatasetInCatalog && (
              <option value={currentDatasetId}>
                {profile?.original_filename ?? `Dataset #${currentDatasetId}`}
              </option>
            )}
            {datasets.map((dataset) => (
              <option key={dataset.id} value={dataset.id}>
                {dataset.original_filename}
              </option>
            ))}
          </select>
          {catalogHasMore && (
            <button
              className="text-link dataset-detail-link"
              onClick={() => void loadMoreDatasets()}
              disabled={catalogLoading}
              type="button"
            >
              {catalogLoading ? 'Loading...' : 'Load more'}
            </button>
          )}
        </div>
      </div>

      {catalogError && (
        <div className="inline-alert inline-alert--error" role="alert">
          <AlertCircle size={16} />Could not load dataset choices: {catalogError}
        </div>
      )}
      {!validDatasetId && (
        <div className="inline-alert inline-alert--error" role="alert">
          <AlertCircle size={16} />{profileError}
        </div>
      )}
      {profileLoading && (
        <div className="catalog-unavailable" role="status">
          <LoaderCircle className="spin" size={23} />
          <strong>Loading dataset profile...</strong>
        </div>
      )}
      {validDatasetId && profileError && (
        <div className="inline-alert inline-alert--error" role="alert">
          <AlertCircle size={16} />{profileError}
        </div>
      )}

      {profile && (
        <>
          <section className="panel dataset-result">
            <div className="panel-heading">
              <div><span className="panel-overline">DATASET METADATA</span><h3>{profile.original_filename}</h3></div>
              <span className="status-pill status-pill--success"><span /> {profile.status}</span>
            </div>
            <div className="dataset-meta-grid">
              <div><span>Dataset ID</span><strong>#{profile.dataset_id}</strong></div>
              <div><span>Original filename</span><strong>{profile.original_filename}</strong></div>
              <div><span>File format</span><strong>{profile.file_format.toUpperCase()}</strong></div>
              <div><span>File size</span><strong>{formatBytes(profile.file_size_bytes)}</strong></div>
              <div><span>Uploaded</span><strong>{new Date(profile.created_at).toLocaleString()}</strong></div>
              <div><span>Processing status</span><strong>{profile.status}</strong></div>
            </div>
          </section>

          <section className="profile-section">
            <div className="profile-heading">
              <div><span className="panel-overline">DATASET PROFILE</span><h2>Quality overview</h2></div>
              <span className="status-pill status-pill--success"><span /> Profile loaded</span>
            </div>
            <div className="quality-cards">
              <div className="quality-card quality-card--primary">
                <span>Overall quality</span>
                <strong>{profile.data_quality.overall_quality_score.toFixed(1)}<small>%</small></strong>
                <div className="quality-meter"><i style={{ width: `${profile.data_quality.overall_quality_score}%` }} /></div>
              </div>
              <div className="quality-card"><span>Total rows</span><strong>{profile.profiling.total_rows.toLocaleString()}</strong></div>
              <div className="quality-card"><span>Total columns</span><strong>{profile.profiling.total_columns.toLocaleString()}</strong></div>
              <div className="quality-card"><span>Missing values</span><strong>{profile.profiling.total_missing_values.toLocaleString()}</strong></div>
              <div className="quality-card"><span>Duplicate rows</span><strong>{profile.profiling.duplicate_rows.toLocaleString()}</strong></div>
            </div>
            <div className="panel profile-table-panel">
              <div className="panel-heading">
                <div><span className="panel-overline">COLUMN INSPECTION</span><h3>Feature profile</h3></div>
                <span className="quiet-label">{columns.length} columns</span>
              </div>
              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Column name</th>
                      <th>Data type</th>
                      <th>Unique values</th>
                      <th>Missing values</th>
                      <th>Mean</th>
                    </tr>
                  </thead>
                  <tbody>
                    {columns.map(([name, item]) => (
                      <tr key={name}>
                        <td><span className="feature-name"><FileSpreadsheet size={14} />{name}</span></td>
                        <td><span className="type-chip">{item.data_type}</span></td>
                        <td>{item.unique_values.toLocaleString()}</td>
                        <td>{item.missing_values.toLocaleString()}</td>
                        <td>{item.statistics?.mean == null ? '—' : item.statistics.mean.toLocaleString(undefined, { maximumFractionDigits: 3 })}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="table-disclaimer">Profile values are calculated by the backend. Raw rows and internal file paths are not displayed.</p>
            </div>
            <p className="result-footnote"><CheckCircle2 size={14} /> Details were loaded from the persisted dataset profile.</p>
          </section>
        </>
      )}
    </div>
  )
}
