import { useContext } from 'react'
import { WorkspaceContext } from './WorkspaceContextState'
import type { WorkspaceContextValue } from './workspaceTypes'

export function useWorkspace(): WorkspaceContextValue {
  const context = useContext(WorkspaceContext)
  if (!context) {
    throw new Error('useWorkspace must be used within a WorkspaceProvider.')
  }
  return context
}
