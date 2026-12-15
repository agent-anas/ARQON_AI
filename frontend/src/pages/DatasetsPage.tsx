import { useRef, useState } from 'react'
import { motion } from 'framer-motion'
import { AlertCircle, CheckCircle2, Database, FileSpreadsheet, LoaderCircle, UploadCloud } from 'lucide-react'
import { getApiErrorMessage, getDatasetProfile, uploadDataset } from '../services/api'
import type { DatasetProfile, DatasetUpload } from '../types/api'

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

export function DatasetsPage() {
  const fileInput = useRef<HTMLInputElement>(null)
  const [upload, setUpload] = useState<DatasetUpload | null>(null)
  const [profile, setProfile] = useState<DatasetProfile | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  async function handleFile(file?: File) {
    if (!file) return
    if (!file.name.toLowerCase().endsWith('.csv')) {
      setError('Only CSV files are supported by the backend.')
      return
    }
    setError('')
    setLoading(true)
    setProfile(null)
    try {
      const saved = await uploadDataset(file)
      setUpload(saved)
      const datasetProfile = await getDatasetProfile(saved.id)
      setProfile(datasetProfile)
    } catch (requestError) {
      setError(getApiErrorMessage(requestError))
    } finally {
      setLoading(false)
    }
  }

  const columns = profile ? Object.entries(profile.profiling.columns) : []

  return (
    <div className="page-content">
      <motion.section className="page-intro" initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }}>
        <div>
          <div className="eyebrow"><span className="eyebrow-line" /> DATA WORKSPACE</div>
          <h1>Datasets</h1>
          <p>Upload a CSV and inspect its profile. Dataset listing and persistence history are not exposed by the current API.</p>
        </div>
        <div className="page-intro-icon"><Database size={22} /></div>
      </motion.section>

      <section className="datasets-layout">
        <article className="panel upload-panel">
          <div className="panel-heading">
            <div><span className="panel-overline">INGESTION</span><h3>Upload a dataset</h3></div>
            <span className="quiet-label">CSV only</span>
          </div>
          <button
            className={`upload-dropzone${loading ? ' upload-dropzone--busy' : ''}`}
            onClick={() => fileInput.current?.click()}
            onDragOver={(event) => event.preventDefault()}
            onDrop={(event) => {
              event.preventDefault()
              void handleFile(event.dataTransfer.files[0])
            }}
            type="button"
            disabled={loading}
          >
            {loading ? <LoaderCircle className="spin" size={27} /> : <UploadCloud size={27} />}
            <strong>{loading ? 'Uploading and profiling...' : 'Drop your CSV file here'}</strong>
            <span>or <em>browse files</em> from your device</span>
            <small>File contents are sent to the configured ARQON backend for dataset processing.</small>
          </button>
          <input
            ref={fileInput}
            type="file"
            accept=".csv,text/csv"
            hidden
            onChange={(event) => void handleFile(event.target.files?.[0])}
          />
          {error && <div className="inline-alert inline-alert--error" role="alert"><AlertCircle size={16} />{error}</div>}
          <div className="upload-footnote"><CheckCircle2 size={15} /> Upload and profile use the connected dataset API.</div>
        </article>

        <article className="panel catalog-panel">
          <div className="panel-heading">
            <div><span className="panel-overline">DATA CATALOG</span><h3>Your workspace</h3></div>
            <span className="status-pill status-pill--muted"><span /> Listing unavailable</span>
          </div>
          <div className="catalog-unavailable">
            <div className="catalog-orbit"><Database size={23} /></div>
            <strong>No dataset listing endpoint</strong>
            <p>The backend supports uploading a dataset and retrieving its profile by ID, but does not expose a catalog route.</p>
          </div>
        </article>
      </section>

      {upload && (
        <section className="panel dataset-result">
          <div className="panel-heading">
            <div><span className="panel-overline">UPLOAD COMPLETE</span><h3>{upload.original_filename}</h3></div>
            <span className="status-pill status-pill--success"><span /> {upload.status}</span>
          </div>
          <div className="dataset-meta-grid">
            <div><span>Dataset ID</span><strong>#{upload.id}</strong></div>
            <div><span>File format</span><strong>{upload.file_format.toUpperCase()}</strong></div>
            <div><span>File size</span><strong>{formatBytes(upload.file_size_bytes)}</strong></div>
            <div><span>Uploaded</span><strong>{new Date(upload.created_at).toLocaleString()}</strong></div>
          </div>
        </section>
      )}

      {profile && (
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
            <div className="quality-card"><span>Rows</span><strong>{profile.profiling.total_rows.toLocaleString()}</strong></div>
            <div className="quality-card"><span>Features</span><strong>{profile.profiling.total_columns.toLocaleString()}</strong></div>
            <div className="quality-card"><span>Missing values</span><strong>{profile.profiling.total_missing_values.toLocaleString()}</strong></div>
            <div className="quality-card"><span>Duplicate rows</span><strong>{profile.profiling.duplicate_rows.toLocaleString()}</strong></div>
          </div>
          <div className="panel profile-table-panel">
            <div className="panel-heading">
              <div><span className="panel-overline">FEATURE INSPECTION</span><h3>Column profile</h3></div>
              <span className="quiet-label">{columns.length} columns</span>
            </div>
            <div className="table-scroll">
              <table className="data-table">
                <thead><tr><th>Feature</th><th>Data type</th><th>Unique values</th><th>Missing values</th><th>Mean</th></tr></thead>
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
            <p className="table-disclaimer">Profile values are calculated by the backend. Raw rows are not displayed here.</p>
          </div>
          <p className="result-footnote"><CheckCircle2 size={14} /> Profile details are from the connected API response.</p>
        </section>
      )}
    </div>
  )
}
