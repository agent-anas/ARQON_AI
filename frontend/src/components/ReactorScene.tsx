import { useRef } from 'react'
import { Canvas, useFrame } from '@react-three/fiber'
import type { Mesh } from 'three'

function ReactorMeshes() {
  const core = useRef<Mesh>(null)
  const orbit = useRef<Mesh>(null)

  useFrame((_, delta) => {
    if (core.current) {
      core.current.rotation.x += delta * 0.13
      core.current.rotation.y += delta * 0.2
    }
    if (orbit.current) orbit.current.rotation.z -= delta * 0.08
  })

  return (
    <>
      <ambientLight intensity={0.75} />
      <pointLight color="#6cf5df" intensity={28} position={[2, 1, 3]} />
      <pointLight color="#d34eb1" intensity={12} position={[-2, -1, 1]} />
      <mesh ref={core}>
        <icosahedronGeometry args={[0.78, 3]} />
        <meshStandardMaterial
          color="#7ce7d7"
          emissive="#17454b"
          emissiveIntensity={1.1}
          metalness={0.65}
          roughness={0.24}
          wireframe
        />
      </mesh>
      <mesh ref={orbit} rotation={[1.14, 0.24, 0.12]}>
        <torusGeometry args={[1.14, 0.012, 10, 120]} />
        <meshBasicMaterial color="#d75ab8" transparent opacity={0.8} />
      </mesh>
      <mesh rotation={[0.26, 1.18, 0.38]}>
        <torusGeometry args={[1.4, 0.008, 8, 120]} />
        <meshBasicMaterial color="#64c8c0" transparent opacity={0.58} />
      </mesh>
      <mesh position={[0.97, 0.46, 0.32]}>
        <sphereGeometry args={[0.055, 16, 16]} />
        <meshBasicMaterial color="#f0a2da" />
      </mesh>
      <mesh position={[-1.13, -0.22, -0.18]}>
        <sphereGeometry args={[0.04, 16, 16]} />
        <meshBasicMaterial color="#7cf2df" />
      </mesh>
    </>
  )
}

export default function ReactorScene() {
  return (
    <Canvas
      className="reactor-canvas"
      camera={{ position: [0, 0, 4], fov: 44 }}
      dpr={[1, 1.5]}
      gl={{ alpha: true, antialias: true }}
      fallback={
        <div className="reactor-fallback" aria-label="Static ARQON reactor visualization">
          <div className="reactor-fallback-core" />
          <div className="reactor-fallback-orbit reactor-fallback-orbit--one" />
          <div className="reactor-fallback-orbit reactor-fallback-orbit--two" />
        </div>
      }
      aria-label="Animated 3D ARQON reactor visualization"
    >
      <ReactorMeshes />
    </Canvas>
  )
}
