const nodes = [
  { x: 27, y: 38, r: 3 },
  { x: 94, y: 25, r: 4 },
  { x: 157, y: 49, r: 3 },
  { x: 222, y: 28, r: 4 },
  { x: 284, y: 55, r: 3 },
  { x: 53, y: 94, r: 4 },
  { x: 122, y: 83, r: 3 },
  { x: 190, y: 102, r: 5 },
  { x: 258, y: 91, r: 3 },
  { x: 27, y: 151, r: 3 },
  { x: 94, y: 137, r: 5 },
  { x: 157, y: 160, r: 3 },
  { x: 222, y: 139, r: 4 },
  { x: 284, y: 159, r: 3 },
]

const edges = [
  [0, 1], [0, 5], [1, 2], [1, 5], [1, 6], [2, 3], [2, 6], [2, 7],
  [3, 4], [3, 7], [3, 8], [4, 8], [5, 6], [5, 9], [5, 10], [6, 7],
  [6, 10], [6, 11], [7, 8], [7, 11], [7, 12], [8, 12], [8, 13],
  [9, 10], [10, 11], [11, 12], [12, 13],
]

export function NeuralNetwork() {
  return (
    <div className="neural-visual" aria-label="Decorative neural network visualization">
      <svg viewBox="0 0 310 190" role="img" aria-hidden="true">
        <defs>
          <linearGradient id="neural-edge" x1="0" x2="1" y1="0" y2="1">
            <stop offset="0" stopColor="#52ddce" stopOpacity=".4" />
            <stop offset="1" stopColor="#d358b5" stopOpacity=".16" />
          </linearGradient>
          <radialGradient id="neural-node">
            <stop offset="0" stopColor="#a1fff1" />
            <stop offset="1" stopColor="#50c5bb" />
          </radialGradient>
        </defs>
        {edges.map(([from, to]) => (
          <line
            key={`${from}-${to}`}
            x1={nodes[from].x}
            y1={nodes[from].y}
            x2={nodes[to].x}
            y2={nodes[to].y}
            stroke="url(#neural-edge)"
            strokeWidth="1"
          />
        ))}
        {nodes.map(({ x, y, r }, index) => (
          <g key={`${x}-${y}`}>
            <circle className={`neural-glow neural-glow--${index % 4}`} cx={x} cy={y} r={r + 6} />
            <circle cx={x} cy={y} r={r} fill="url(#neural-node)" />
          </g>
        ))}
      </svg>
      <span className="neural-caption"><i /> INFERENCE NETWORK</span>
    </div>
  )
}
