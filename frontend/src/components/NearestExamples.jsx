import React from 'react'
import './NearestExamples.css'

function NearestExamples({ examples }) {
  if (!examples || examples.length === 0) {
    return <div className="no-examples">No similar examples found.</div>
  }

  const getSimilarityColor = (similarity) => {
    if (similarity > 0.7) return '#4caf50'
    if (similarity > 0.4) return '#ff9800'
    return '#f44336'
  }

  return (
    <div className="nearest-examples">
      {examples.map((example, idx) => (
        <div key={idx} className="example-card">
          <div className="example-header">
            <span className="example-number">#{idx + 1}</span>
            <span
              className="similarity-badge"
              style={{ backgroundColor: getSimilarityColor(example.similarity) }}
            >
              {(example.similarity * 100).toFixed(0)}% similar
            </span>
            {example.category && (
              <span className="category-badge">{example.category}</span>
            )}
          </div>
          <div className="example-question">
            <strong>Q:</strong> {example.question}
          </div>
          <div className="example-answer">
            <strong>A:</strong> {example.correct}
          </div>
        </div>
      ))}
    </div>
  )
}

export default NearestExamples
