import React, { useState } from 'react'

export default function App() {
  const [text, setText] = useState('Salom dunyo')
  const [text2, setText2] = useState('Dunyo salom')
  const [embedding, setEmbedding] = useState(null)
  const [similarity, setSimilarity] = useState(null)

  async function getEmbedding() {
    const res = await fetch('/api/embed', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
    })
    const j = await res.json()
    setEmbedding(j.embedding)
  }

  async function compare() {
    const res = await fetch('/api/compare', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text1: text, text2 }),
    })
    const j = await res.json()
    setSimilarity(j.cosine)
  }

  return (
    <div style={{ padding: 20, fontFamily: 'Arial, sans-serif' }}>
      <h1>Uzbek Embedding Interface</h1>
      <div style={{ marginBottom: 12 }}>
        <label>Text:</label>
        <br />
        <textarea rows={3} cols={60} value={text} onChange={(e) => setText(e.target.value)} />
      </div>
      <div style={{ marginBottom: 12 }}>
        <label>Text 2 (for compare):</label>
        <br />
        <input style={{ width: '60%' }} value={text2} onChange={(e) => setText2(e.target.value)} />
      </div>
      <div style={{ marginBottom: 12 }}>
        <button onClick={getEmbedding}>Get Embedding</button>
        <button onClick={compare} style={{ marginLeft: 8 }}>Compare</button>
      </div>
      <div>
        <h3>Embedding (first 10 dims)</h3>
        <pre style={{ maxHeight: 200, overflow: 'auto', background: '#f5f5f5', padding: 8 }}>{embedding ? JSON.stringify(embedding.slice(0, 10)) : '—'}</pre>
      </div>
      <div>
        <h3>Cosine similarity</h3>
        <div>{similarity !== null ? similarity.toFixed(4) : '—'}</div>
      </div>
    </div>
  )
}
