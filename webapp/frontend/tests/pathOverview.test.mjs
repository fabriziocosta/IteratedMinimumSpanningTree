import test from 'node:test'
import assert from 'node:assert/strict'
import { partitionPath, pathBands } from '../src/pathOverview.ts'

function assertCoverage(bands, total) {
 const buckets=bands.flatMap(b=>b.buckets)
 assert.equal(buckets[0].start,0)
 assert.equal(buckets.at(-1).end,total)
 assert.equal(buckets[0].representative,0)
 assert.equal(buckets.at(-1).representative,total-1)
 let cursor=0
 for(const bucket of buckets) {
  assert.equal(bucket.start,cursor)
  assert.equal(bucket.count,bucket.end-bucket.start)
  assert.ok(bucket.representative>=bucket.start&&bucket.representative<bucket.end)
  cursor=bucket.end
 }
 assert.equal(cursor,total)
}
test('overview represents full path with bounded contact sheet, including endpoints',()=>{
 for(const n of [1,2,19,70,10000]){
  const bands=pathBands(n,6,4)
  assert.equal(bands.length,1)
  assert.equal(bands[0].buckets.length,Math.min(n,24))
  assertCoverage(bands,n)
 }
})
test('focus expands only chosen range; before and after each fit one row and cover entire path',()=>{
 const total=10000
 const initial=pathBands(total,6,4)
 let chosen=initial[0].buckets[11]
 for(let depth=0;depth<8;depth++) {
  const bands=pathBands(total,6,4,chosen)
  assert.deepEqual(bands.map(b=>b.kind),['before','focus','after'])
  assert.ok(bands[0].buckets.length<=6)
  assert.ok(bands[2].buckets.length<=6)
  assert.equal(bands[1].range.start,chosen.start)
  assert.equal(bands[1].range.end,chosen.end)
  assertCoverage(bands,total)
  if(chosen.count===1) break
  const next=bands[1].buckets[Math.floor(bands[1].buckets.length/2)]
  assert.ok(next.count<chosen.count)
  chosen=next
 }
 assert.equal(chosen.count,1)
})
test('first and last range focus omit empty context and tiny mobile layouts still subdivide',()=>{
 for(const range of [{start:0,end:100},{start:900,end:1000}]){
  const bands=pathBands(1000,1,3,range)
  assert.equal(bands.length,2)
  assertCoverage(bands,1000)
  assert.equal(bands.find(b=>b.kind==='focus').buckets.length,2)
 }
 assert.deepEqual(partitionPath({start:0,end:0},6,0),[])
})
