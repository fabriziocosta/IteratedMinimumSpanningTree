import test from 'node:test'
import assert from 'node:assert/strict'
import { nearestVisiblePoints } from '../src/visibleNeighbors.ts'
import { formatDuration } from '../src/formatDuration.ts'

test('legend selection reranks from every eligible row instead of filtering a fixed top-k',()=>{
  const points=Array.from({length:12},(_,i)=>({id:String(i),x:i,y:0,label:i===0||i>=7?'bird':'plane'}))
  const result=nearestVisiblePoints(points,'0',3,p=>p.label==='bird')
  assert.deepEqual(result.neighbors.map(p=>p.id),['7','8','9'])
  assert.deepEqual(result.neighbors.map(p=>p.distance),[7,8,9])
  assert.deepEqual(nearestVisiblePoints(points,'1',3,p=>p.label==='bird').neighbors,[])
  assert.equal(nearestVisiblePoints(points,'missing',3,()=>true),null)
  assert.deepEqual(nearestVisiblePoints(points,'0',10,p=>p.label==='bird').neighbors.map(p=>p.id),['7','8','9','10','11'])
})
test('durations use seconds, minutes, hours and days',()=>{
  assert.equal(formatDuration(59),'59s')
  assert.equal(formatDuration(60),'1m 0s')
  assert.equal(formatDuration(6931),'1h 55m')
  assert.equal(formatDuration(3600),'1h 0m')
  assert.equal(formatDuration(86399),'23h 59m')
  assert.equal(formatDuration(86400),'1d 0h')
  assert.equal(formatDuration(183600),'2d 3h')
  assert.equal(formatDuration(Infinity),'—')
})
