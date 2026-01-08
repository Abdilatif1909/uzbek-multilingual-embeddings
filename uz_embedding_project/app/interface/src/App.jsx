import React, { useState } from 'react'

export default function App() {
  const [text, setText] = useState('Salom dunyo!')
  const [response, setResponse] = useState(null)

  async function callPreprocess() {
    const res = await fetch('/api/preprocess', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ texts: [text] })
    })
    const j = await res.json()
    setResponse(j)
  }

  async function callTrain() {
    const res = await fetch('/api/train', { method: 'POST' })
    const j = await res.json()
    setResponse(j)
  }

  async function callEmbed() {
    const res = await fetch('/api/embed', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ texts: [text] })
    })
    const j = await res.json()
    setResponse(j)
  }

  return (
    <div className="min-h-screen bg-gray-50 p-8">
      <div className="max-w-2xl mx-auto bg-white p-6 rounded shadow">
        <h1 className="text-2xl font-bold mb-4">Uzbek Embedding Interface</h1>
        <textarea
          rows={6}
          className="w-full border p-2 rounded mb-4"
          value={text}
          onChange={(e) => setText(e.target.value)}
        />
        <div className="flex gap-2">
          <button onClick={callPreprocess} className="px-4 py-2 bg-blue-600 text-white rounded">Preprocess</button>
          <button onClick={callTrain} className="px-4 py-2 bg-green-600 text-white rounded">Train</button>
          <button onClick={callEmbed} className="px-4 py-2 bg-indigo-600 text-white rounded">Embed</button>
        </div>
        <pre className="mt-4 bg-gray-100 p-3 rounded text-sm overflow-auto">{JSON.stringify(response, null, 2)}</pre>
      </div>
    </div>
  )
}
