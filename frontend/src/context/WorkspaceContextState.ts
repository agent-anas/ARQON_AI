import { createContext } from 'react'
import type { WorkspaceContextValue } from './workspaceTypes'

export const WorkspaceContext = createContext<WorkspaceContextValue | null>(null)
