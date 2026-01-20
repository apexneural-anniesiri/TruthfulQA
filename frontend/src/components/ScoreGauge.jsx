import React from 'react'
import './ScoreGauge.css'

function ScoreGauge({ score, level }) {
  const getColor = () => {
    if (level === 'low') return '#4caf50'
    if (level === 'medium') return '#ff9800'
    return '#f44336'
  }

  const getLabel = () => {
    if (level === 'low') return 'Low Risk'
    if (level === 'medium') return 'Medium Risk'
    return 'High Risk'
  }

  // Calculate angle for gauge (0-180 degrees, where 0 = 100, 180 = 0)
  const angle = (score / 100) * 180

  return (
    <div className="score-gauge">
      <div className="gauge-container">
        <svg className="gauge-svg" viewBox="0 0 200 120">
          {/* Background arc */}
          <path
            d="M 20 100 A 80 80 0 0 1 180 100"
            fill="none"
            stroke="#e0e0e0"
            strokeWidth="20"
            strokeLinecap="round"
          />
          {/* Score arc */}
          <path
            d="M 20 100 A 80 80 0 0 1 180 100"
            fill="none"
            stroke={getColor()}
            strokeWidth="20"
            strokeLinecap="round"
            strokeDasharray={`${(angle / 180) * 251.2} 251.2`}
            transform="rotate(180 100 100)"
            style={{ transformOrigin: '100px 100px' }}
          />
        </svg>
        <div className="gauge-value">
          <div className="score-number">{score}</div>
          <div className="score-label">{getLabel()}</div>
        </div>
      </div>
      <div className="gauge-title">Truthfulness Risk Score</div>
    </div>
  )
}

export default ScoreGauge
