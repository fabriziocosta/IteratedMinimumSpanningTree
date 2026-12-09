export function FullGraphLink({ source, layout = 'dot' }: { source: string; layout?: 'dot' | 'force' }) {
  return <a className="graph-full-view" href={`/?${new URLSearchParams({ graph: source, layout })}`} target="_blank" rel="noreferrer" title="Open this graph in a new tab">
    <svg aria-hidden="true" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
      <path d="M9 2.5h4.5V7m0-4.5L7.75 8.25" /><path d="M12 8.5V13H3V4h4.5" />
    </svg>
    Full view
  </a>
}
