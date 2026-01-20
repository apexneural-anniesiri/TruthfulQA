import React from 'react'
import './HighlightedText.css'

function HighlightedText({ text, riskLevel }) {
  const getHighlightClass = () => {
    if (riskLevel === 'low') return 'highlight-low'
    if (riskLevel === 'medium') return 'highlight-medium'
    return 'highlight-high'
  }

  return (
    <div className={`highlighted-text ${getHighlightClass()}`}>
      {text}
    </div>
  )
}

export default HighlightedText
