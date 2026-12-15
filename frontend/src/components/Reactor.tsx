import { lazy, Suspense } from 'react'
import { useReducedMotion } from 'framer-motion'

const ReactorScene = lazy(() => import('./ReactorScene'))

function ReactorFallback() {
  return (
    <div className="reactor-fallback" aria-label="Static ARQON reactor visualization">
      <div className="reactor-fallback-core" />
      <div className="reactor-fallback-orbit reactor-fallback-orbit--one" />
      <div className="reactor-fallback-orbit reactor-fallback-orbit--two" />
    </div>
  )
}

export function Reactor() {
  const reducedMotion = useReducedMotion()
  if (reducedMotion) return <ReactorFallback />
  return <Suspense fallback={<ReactorFallback />}><ReactorScene /></Suspense>
}
