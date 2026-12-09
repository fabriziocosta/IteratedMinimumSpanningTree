import React from 'react'
import ReactDOM from 'react-dom/client'
import App from './App'
import { FullGraphPage } from './GraphViewport'
import './style.css'
import './workspace.css'

const params = new URLSearchParams(window.location.search)
const graph = params.get('graph')

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>{graph ? <FullGraphPage source={graph} layout={params.get('layout') === 'force' ? 'force' : 'dot'} /> : <App />}</React.StrictMode>,
)
