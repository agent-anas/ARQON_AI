import { render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { describe, expect, it, vi } from 'vitest'
import { Sidebar } from './Sidebar'

describe('workspace navigation', () => {
  it('labels unsupported backend views as unavailable', () => {
    render(
      <MemoryRouter initialEntries={['/dashboard']}>
        <Sidebar
          collapsed={false}
          onToggleCollapsed={vi.fn()}
          mobileOpen={false}
          onClose={vi.fn()}
        />
      </MemoryRouter>,
    )

    expect(screen.getByRole('link', { name: /Model registry/ })).toHaveTextContent('Unavailable')
    expect(screen.getByRole('link', { name: /Explainability/ })).toHaveTextContent('Unavailable')
    expect(screen.getByRole('link', { name: /AEI recommendations/ })).toBeInTheDocument()
  })
})
