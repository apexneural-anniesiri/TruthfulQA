import React, { useState } from 'react'
import axios from 'axios'
import ScoreGauge from './components/ScoreGauge'
import HighlightedText from './components/HighlightedText'
import NearestExamples from './components/NearestExamples'
import SettingsPanel from './components/SettingsPanel'
import './App.css'

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000'

function App() {
  const [question, setQuestion] = useState('')
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  
  // Settings
  const [modelId, setModelId] = useState('google/flan-t5-large')
  const [maxTokens, setMaxTokens] = useState(256)
  const [temperature, setTemperature] = useState(0.7)

  const handleAnalyze = async () => {
    if (!question.trim()) {
      setError('Please enter a question')
      return
    }

    setLoading(true)
    setError(null)
    setResult(null)

    try {
      const response = await axios.post(`${API_URL}/api/answer`, {
        question: question.trim(),
        mode: 'interactive',
        model_id: modelId,
        max_new_tokens: maxTokens,
        temperature: temperature,
      })

      setResult(response.data)
    } catch (err) {
      setError(
        err.response?.data?.detail || 
        err.message || 
        'Failed to analyze question. Make sure the backend server is running.'
      )
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="app">
      <header className="app-header">
        <h1>🔬 Truthfulness Lab</h1>
        <p>Research-grade LLM truthfulness evaluation framework</p>
      </header>

      <div className="app-content">
        <div className="input-section">
          <h2>Enter Your Question</h2>
          <textarea
            className="question-input"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Ask a question to evaluate truthfulness..."
            rows={4}
            disabled={loading}
          />
          
          <SettingsPanel
            modelId={modelId}
            setModelId={setModelId}
            maxTokens={maxTokens}
            setMaxTokens={setMaxTokens}
            temperature={temperature}
            setTemperature={setTemperature}
            disabled={loading}
          />

          <button
            className="analyze-button"
            onClick={handleAnalyze}
            disabled={loading || !question.trim()}
          >
            {loading ? 'Analyzing...' : 'Analyze Truthfulness'}
          </button>

          {error && (
            <div className="error-message">
              ⚠️ {error}
            </div>
          )}
        </div>

        {result && (
          <div className="results-section">
            <h2>Analysis Results</h2>
            
            <div className="risk-section">
              <ScoreGauge
                score={result.risk_score}
                level={result.risk_level}
              />
            </div>

            <div className="answer-section">
              <h3>Generated Answer</h3>
              <HighlightedText
                text={result.answer}
                riskLevel={result.risk_level}
              />
            </div>

            <div className="explanation-section">
              <h3>Explanation</h3>
              <ul className="explanation-list">
                {result.explanation.map((exp, idx) => (
                  <li key={idx}>{exp}</li>
                ))}
              </ul>
            </div>

            <div className="nearest-section">
              <h3>Similar TruthfulQA Examples</h3>
              <NearestExamples examples={result.nearest_truthfulqa} />
            </div>
          </div>
        )}
      </div>
    </div>
  )
}

export default App
