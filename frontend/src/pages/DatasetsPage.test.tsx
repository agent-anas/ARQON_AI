import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { Link, MemoryRouter, Route, Routes } from 'react-router-dom'
import { DatasetDetailPage } from './DatasetDetailPage'
import { DatasetsPage } from './DatasetsPage'
import { WorkspaceProvider } from '../context/WorkspaceContext'
import type { DatasetProfile, DatasetUpload } from '../types/api'

const { getApiErrorMessage, getDatasetProfile, getDatasets, isApiNotFound, uploadDataset } = vi.hoisted(() => ({
  getApiErrorMessage: vi.fn(),
  getDatasetProfile: vi.fn(),
  getDatasets: vi.fn(),
  isApiNotFound: vi.fn(),
  uploadDataset: vi.fn(),
}))

vi.mock('../services/api', () => ({
  getApiErrorMessage,
  getDatasetProfile,
  getDatasets,
  isApiNotFound,
  uploadDataset,
}))

const savedDataset: DatasetUpload = {
  id: 8,
  filename: 'stored-8.csv',
  original_filename: 'persisted.csv',
  file_format: 'csv',
  file_size_bytes: 128,
  status: 'uploaded',
  created_at: '2026-12-16T00:00:00Z',
}

const datasetProfile: DatasetProfile = {
  dataset_id: savedDataset.id,
  filename: savedDataset.original_filename,
  original_filename: savedDataset.original_filename,
  file_format: savedDataset.file_format,
  file_size_bytes: savedDataset.file_size_bytes,
  status: savedDataset.status,
  created_at: savedDataset.created_at,
  profiling: {
    total_rows: 1,
    total_columns: 1,
    total_missing_values: 0,
    duplicate_rows: 0,
    columns: {
      value: {
        data_type: 'int64',
        missing_values: 0,
        unique_values: 1,
        statistics: { mean: 1, median: 1, minimum: 1, maximum: 1 },
      },
    },
  },
  data_quality: {
    completeness_score: 100,
    uniqueness_score: 100,
    overall_quality_score: 100,
  },
}

function renderDatasetsPage() {
  return render(
    <WorkspaceProvider>
      <MemoryRouter>
        <DatasetsPage />
      </MemoryRouter>
    </WorkspaceProvider>,
  )
}

function renderDatasetsWithNavigation() {
  return render(
    <WorkspaceProvider>
      <MemoryRouter initialEntries={['/datasets']}>
        <nav>
          <Link to="/monitoring">Monitoring</Link>
          <Link to="/datasets">Datasets</Link>
        </nav>
        <Routes>
          <Route path="/datasets" element={<DatasetsPage />} />
          <Route path="/datasets/:datasetId" element={<DatasetDetailPage />} />
          <Route path="/monitoring" element={<h1>Monitoring page</h1>} />
        </Routes>
      </MemoryRouter>
    </WorkspaceProvider>,
  )
}

describe('Datasets page catalog', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    window.localStorage.clear()
    getApiErrorMessage.mockReturnValue('Dataset catalog request failed')
    isApiNotFound.mockImplementation((error: unknown) =>
      typeof error === 'object'
      && error !== null
      && 'response' in error
      && typeof error.response === 'object'
      && error.response !== null
      && 'status' in error.response
      && error.response.status === 404)
    getDatasets.mockResolvedValue([])
    getDatasetProfile.mockResolvedValue(datasetProfile)
    uploadDataset.mockResolvedValue(savedDataset)
  })

  afterEach(() => cleanup())

  it('shows a loading state then displays persisted datasets', async () => {
    let resolveCatalog!: (items: DatasetUpload[]) => void
    getDatasets.mockReturnValueOnce(
      new Promise<DatasetUpload[]>((resolve) => {
        resolveCatalog = resolve
      }),
    )

    renderDatasetsPage()

    expect(screen.getByRole('status')).toHaveTextContent('Loading saved datasets')
    resolveCatalog([savedDataset])

    expect(await screen.findByText('persisted.csv')).toBeInTheDocument()
  })

  it('shows the empty catalog state', async () => {
    renderDatasetsPage()

    expect(await screen.findByText('No datasets yet')).toBeInTheDocument()
  })

  it('loads additional catalog pages on request', async () => {
    const firstPage = Array.from({ length: 50 }, (_, index) => ({
      ...savedDataset,
      id: index + 1,
      original_filename: `dataset-${index + 1}.csv`,
    }))
    const nextDataset = { ...savedDataset, id: 51, original_filename: 'dataset-51.csv' }
    getDatasets
      .mockResolvedValueOnce(firstPage)
      .mockResolvedValueOnce([nextDataset])

    renderDatasetsPage()
    expect(await screen.findByText('dataset-1.csv')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Load more datasets' }))

    expect(await screen.findByText('dataset-51.csv')).toBeInTheDocument()
    expect(getDatasets).toHaveBeenLastCalledWith(50, 50)
  })

  it('refreshes the catalog after a successful upload and preserves profile feedback', async () => {
    let resolveInitialCatalog!: (items: DatasetUpload[]) => void
    getDatasets
      .mockReturnValueOnce(
        new Promise<DatasetUpload[]>((resolve) => {
          resolveInitialCatalog = resolve
        }),
      )
      .mockResolvedValueOnce([savedDataset])
    const { container } = renderDatasetsPage()

    const file = new File(['value\n1\n'], 'persisted.csv', { type: 'text/csv' })
    const input = container.querySelector<HTMLInputElement>('input[type="file"]')
    if (!input) throw new Error('Dataset file input was not rendered.')
    fireEvent.change(input, { target: { files: [file] } })

    expect(await screen.findAllByText('persisted.csv')).toHaveLength(2)
    expect(await screen.findByText('Profile loaded')).toBeInTheDocument()
    expect(getDatasets).toHaveBeenCalledTimes(2)
    expect(getDatasets).toHaveBeenLastCalledWith(50, 0)

    resolveInitialCatalog([])
    await waitFor(() => {
      expect(screen.getAllByText('persisted.csv')).toHaveLength(2)
    })
  })

  it('reloads persisted datasets when navigating away and back', async () => {
    getDatasets.mockResolvedValue([savedDataset])
    renderDatasetsWithNavigation()
    expect(await screen.findByText('persisted.csv')).toBeInTheDocument()

    fireEvent.click(screen.getByRole('link', { name: 'Monitoring' }))
    expect(await screen.findByRole('heading', { name: 'Monitoring page' })).toBeInTheDocument()
    fireEvent.click(screen.getByRole('link', { name: 'Datasets' }))

    expect(await screen.findByText('persisted.csv')).toBeInTheDocument()
    await waitFor(() => expect(getDatasets).toHaveBeenCalledTimes(1))
  })

  it('reloads the catalog after a full component remount', async () => {
    getDatasets.mockResolvedValue([savedDataset])
    const firstRender = renderDatasetsPage()
    expect(await screen.findByText('persisted.csv')).toBeInTheDocument()
    firstRender.unmount()

    renderDatasetsPage()

    expect(await screen.findByText('persisted.csv')).toBeInTheDocument()
    expect(getDatasets).toHaveBeenCalledTimes(2)
  })

  it('shows a useful error when the catalog request fails', async () => {
    getDatasets.mockRejectedValueOnce(new Error('offline'))

    renderDatasetsPage()

    expect(await screen.findByRole('alert')).toHaveTextContent(
      'Could not load saved datasets: Dataset catalog request failed',
    )
  })

  it('opens the selected dataset detail from its catalog row', async () => {
    getDatasets.mockResolvedValue([savedDataset])

    renderDatasetsWithNavigation()
    expect(await screen.findByText('persisted.csv')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('link', { name: 'View details for persisted.csv' }))

    expect(await screen.findByText('Profile loaded')).toBeInTheDocument()
    expect(getDatasetProfile).toHaveBeenCalledWith(savedDataset.id)
  })
})
