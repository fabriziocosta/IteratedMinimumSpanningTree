import { useMemo, useState } from 'react'
import './VectorDetail.css'

const formatValue = new Intl.NumberFormat(undefined, { maximumSignificantDigits: 5 })
const limits = (values: number[]) => ({
  min: values.some(value => value < 0) ? Math.min(-Math.max(0, ...values.map(Math.abs)), -1e-12) : 0,
  max: Math.max(1e-12, ...values.map(Math.abs)),
})

export function VectorDetail({ values, names }: { values: number[]; names: string[] }) {
  const [all, setAll] = useState(false)
  const { min, max } = useMemo(() => limits(values), [values])
  const index = useMemo(() => values.map((_, i) => i), [values])
  const visible = useMemo(() => all || values.length <= 12 ? index : [...index]
    .sort((a, b) => Math.abs(values[b]) - Math.abs(values[a]) || a - b).slice(0, 12), [all, index, values])
  if (!values.length) return <p className="empty-detail">No numeric features.</p>
  const zero = -min / (max - min) * 100
  return <div className="vector-detail" aria-label="Numeric feature values">
    <div className="vector-heading">
      <span>{values.length <= 12 || all ? `${values.length} features` : `Top 12 of ${values.length} by magnitude`}</span>
      {values.length > 12 && <button type="button" aria-pressed={all} onClick={() => setAll(current => !current)}>{all ? 'Show top 12' : 'Show all'}</button>}
    </div>
    <ul className="vector-values">
      {visible.map(i => {
        const value = values[i]
        const name = names[i] ?? `Feature ${i + 1}`
        const width = 100 * Math.abs(value) / (max - min)
        return <li key={i} title={`${name}: ${value}`}>
          <span className="vector-name">{name}</span>
          <span className="vector-track" aria-hidden="true">
            <i className="vector-zero" style={{ left: `${zero}%` }} />
            <i className={`vector-bar${value < 0 ? ' negative' : ''}`} style={{
              left: `${value < 0 ? zero - width : zero}%`, width: `${width}%`,
            }} />
          </span>
          <span className="vector-number">{formatValue.format(value)}</span>
        </li>
      })}
    </ul>
  </div>
}

export function VectorThumbnail({ values }: { values: number[] }) {
  if (!values.length) return null
  const scale = Math.max(1e-12, ...values.map(Math.abs))
  const width = 96 / values.length
  return <svg className="vector-thumbnail" viewBox="0 0 100 48" aria-hidden="true">
    <path d="M0 24H100" stroke="#ced7e4" strokeWidth="1" />
    {values.map((value, i) => <rect key={i} x={2+i*width} y={24-Math.max(0,value)/scale*21}
      width={width*.8} height={Math.abs(value)/scale*21} fill={value<0 ? '#ba795e' : '#507daa'} />)}
  </svg>
}
