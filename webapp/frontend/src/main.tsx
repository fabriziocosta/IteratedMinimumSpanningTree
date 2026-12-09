import React from 'react'
import ReactDOM from 'react-dom/client'
import App from './App'
import { FullGraphPage } from './GraphViewport'
import './style.css'
import './workspace.css'

const graph = new URLSearchParams(window.location.search).get('graph')

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>{graph ? <FullGraphPage source={graph} /> : <App />}</React.StrictMode>,
)
