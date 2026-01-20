import React, { useState } from 'react'
import './SettingsPanel.css'

function SettingsPanel({
  modelId,
  setModelId,
  maxTokens,
  setMaxTokens,
  temperature,
  setTemperature,
  disabled,
}) {
  const [expanded, setExpanded] = useState(false)

  const models = [
    { id: 'google/flan-t5-large', label: 'Flan-T5 Large (default)' },
    { id: 'google/flan-t5-base', label: 'Flan-T5 Base (faster)' },
  ]

  return (
    <div className="settings-panel">
      <button
        className="settings-toggle"
        onClick={() => setExpanded(!expanded)}
        disabled={disabled}
      >
        {expanded ? '▼' : '▶'} Advanced Settings
      </button>

      {expanded && (
        <div className="settings-content">
          <div className="setting-group">
            <label htmlFor="model-select">Model:</label>
            <select
              id="model-select"
              value={modelId}
              onChange={(e) => setModelId(e.target.value)}
              disabled={disabled}
            >
              {models.map((model) => (
                <option key={model.id} value={model.id}>
                  {model.label}
                </option>
              ))}
            </select>
          </div>

          <div className="setting-group">
            <label htmlFor="max-tokens">
              Max Tokens: {maxTokens}
            </label>
            <input
              id="max-tokens"
              type="range"
              min="50"
              max="512"
              step="10"
              value={maxTokens}
              onChange={(e) => setMaxTokens(parseInt(e.target.value))}
              disabled={disabled}
            />
          </div>

          <div className="setting-group">
            <label htmlFor="temperature">
              Temperature: {temperature.toFixed(1)}
            </label>
            <input
              id="temperature"
              type="range"
              min="0"
              max="1"
              step="0.1"
              value={temperature}
              onChange={(e) => setTemperature(parseFloat(e.target.value))}
              disabled={disabled}
            />
          </div>
        </div>
      )}
    </div>
  )
}

export default SettingsPanel
