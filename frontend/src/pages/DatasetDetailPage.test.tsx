import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { Link, MemoryRouter, Route, Routes, useNavigate } from 'react-router-dom'
import { DatasetDetailPage } from './DatasetDetailPage'
import { WorkspaceProvider } from '../context/WorkspaceContext'
import type { DatasetProfile, DatasetUpload } from '../types/api'

const { getApiErrorMessage, getDatasetProfile, getDatasets, isApiNotFound } = vi.hoisted(() => ({
  getApiErrorMessage: vi.fn(),
  getDatasetProfile: vi.fn(),
  getDatasets: vi.fn(),
  isApiNotFound: vi.fn(),
}))

vi.mock('../services/api', () => ({
  getApiErrorMessage,
  getDatasetProfile,
  getDatasets,
  isApiNotFound,
}))

const catalog: DatasetUpload[] = [10, 11].map((id) => ({
  id,
  filename: `stored-${id}.csv`,
  original_filename: `dataset-${id}.csv`,
  file_format: 'csv',
  file_size_bytes: id * 100,
  status: 'uploaded',
  created_at: `2026-12-${id}T00:00:00Z`,
}))

function profileFor(datasetId: number): DatasetProfile {
  const rows = datasetId * 2
  const filename = `dataset-${datasetId}.csv`
  return {
    dataset_id: datasetId,
    filename,
    original_filename: filename,
    file_format: 'csv',
    file_size_bytes: datasetId * 100,
    status: 'uploaded',
    created_at: `2026-12-${datasetId}T00:00:00Z`,
    profiling: {
      total_rows: rows,
      total_columns: 1,
      total_missing_values: 1,
      duplicate_rows: 0,
      columns: {
        value: {
          data_type: 'int64',
          missing_values: 1,
          unique_values: rows,
          statistics: {
            mean: datasetId,
            median: datasetId,
            minimum: datasetId,
            maximum: datasetId,
          },
        },
      },
    },
    data_quality: {
      completeness_score: 99,
      uniqueness_score: 100,
      overall_quality_score: 99.5,
    },
  }
}

function renderDetailPage(path: string) {
  return render(
    <WorkspaceProvider>
      <MemoryRouter initialEntries={[path]}>
        <nav>
          <Link to="/datasets">Catalog route</Link>
          <Link to="/datasets/10">Open dataset details</Link>
          <BrowserBackAction />
        </nav>
        <Routes>
          <Route path="/dashboard" element={<h1>Dashboard</h1>} />
          <Route path="/datasets" element={<h1>Dataset Catalog</h1>} />
          <Route path="/datasets/:datasetId" element={<DatasetDetailPage />} />
        </Routes>
      </MemoryRouter>
    </WorkspaceProvider>,
  )
}

function BrowserBackAction() {
  const navigate = useNavigate()
  return <button onClick={() => navigate(-1)} type="button">Browser back</button>
}

describe('Dataset detail page', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    window.localStorage.clear()
    getApiErrorMessage.mockReturnValue('Dataset details could not be loaded.')
    isApiNotFound.mockReturnValue(false)
    getDatasets.mockResolvedValue(catalog)
    getDatasetProfile.mockImplementation(async (datasetId: number) => profileFor(datasetId))
  })

  afterEach(() => cleanup())

  it('loads the selected dataset profile and metadata by URL ID', async () => {
    renderDetailPage('/datasets/10')

    expect(await screen.findByRole('heading', { name: 'dataset-10.csv', level: 3 })).toBeInTheDocument()
    expect(getDatasetProfile).toHaveBeenCalledWith(10)
    expect(screen.getByText('#10')).toBeInTheDocument()
    expect(screen.getByText('Total rows').parentElement).toHaveTextContent('20')
    expect(screen.getByRole('row', { name: /value int64 20 1 10/ })).toBeInTheDocument()
  })

  it('loads a different profile when switching datasets', async () => {
    renderDetailPage('/datasets/10')
    await screen.findByRole('heading', { name: 'dataset-10.csv', level: 3 })

    fireEvent.change(screen.getByLabelText('Switch dataset'), {
      target: { value: '11' },
    })

    expect(await screen.findByRole('heading', { name: 'dataset-11.csv', level: 3 })).toBeInTheDocument()
    expect(getDatasetProfile).toHaveBeenNthCalledWith(1, 10)
    expect(getDatasetProfile).toHaveBeenNthCalledWith(2, 11)
    expect(screen.getByText('Total rows').parentElement).toHaveTextContent('22')
  })

  it('reloads the selected profile after a browser-style remount', async () => {
    const firstRender = renderDetailPage('/datasets/11')
    expect(await screen.findByRole('heading', { name: 'dataset-11.csv', level: 3 })).toBeInTheDocument()
    firstRender.unmount()

    renderDetailPage('/datasets/11')

    expect(await screen.findByRole('heading', { name: 'dataset-11.csv', level: 3 })).toBeInTheDocument()
    expect(getDatasetProfile).toHaveBeenCalledTimes(2)
    expect(getDatasetProfile).toHaveBeenLastCalledWith(11)
  })

  it('returns to the catalog', async () => {
    renderDetailPage('/datasets/10')
    await screen.findByRole('heading', { name: 'dataset-10.csv', level: 3 })

    fireEvent.click(screen.getByRole('link', { name: 'Back to Datasets' }))

    expect(await screen.findByRole('heading', { name: 'Dataset Catalog' })).toBeInTheDocument()
    expect(JSON.parse(window.localStorage.getItem('arqon.workspace.v1') ?? '{}').selectedDatasetId)
      .toBe(10)
    expect(getDatasets).toHaveBeenCalledTimes(1)
  })

  it('shows the Dashboard, Datasets, and current-page breadcrumb', async () => {
    renderDetailPage('/datasets/10')

    const breadcrumb = await screen.findByRole('navigation', { name: 'Breadcrumb' })
    expect(breadcrumb).toHaveTextContent('Dashboard')
    expect(breadcrumb).toHaveTextContent('Datasets')
    expect(breadcrumb).toHaveTextContent('Dataset Details')

    fireEvent.click(screen.getByRole('link', { name: 'Datasets' }))
    expect(await screen.findByRole('heading', { name: 'Dataset Catalog' })).toBeInTheDocument()
  })

  it('keeps browser back navigation working after returning to the catalog', async () => {
    renderDetailPage('/datasets/10')
    await screen.findByRole('heading', { name: 'dataset-10.csv', level: 3 })
    fireEvent.click(screen.getByRole('link', { name: 'Back to Datasets' }))
    await screen.findByRole('heading', { name: 'Dataset Catalog' })

    fireEvent.click(screen.getByRole('link', { name: 'Open dataset details' }))
    expect(await screen.findByRole('heading', { name: 'dataset-10.csv', level: 3 })).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Browser back' }))

    expect(await screen.findByRole('heading', { name: 'Dataset Catalog' })).toBeInTheDocument()
  })

  it('shows an error when the dataset ID is missing', async () => {
    render(
      <WorkspaceProvider>
        <MemoryRouter>
          <DatasetDetailPage />
        </MemoryRouter>
      </WorkspaceProvider>,
    )

    expect(await screen.findByRole('alert')).toHaveTextContent(
      'A valid dataset ID is required',
    )
    expect(getDatasetProfile).not.toHaveBeenCalled()
  })

  it('shows the backend not-found error for an unknown dataset ID', async () => {
    getApiErrorMessage.mockReturnValue('Dataset not found')
    getDatasetProfile.mockRejectedValueOnce(new Error('not found'))

    renderDetailPage('/datasets/999')

    expect(await screen.findByRole('alert')).toHaveTextContent('Dataset not found')
    await waitFor(() => expect(getDatasetProfile).toHaveBeenCalledWith(999))
  })
})
