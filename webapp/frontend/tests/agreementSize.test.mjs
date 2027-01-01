import test from 'node:test'
import assert from 'node:assert/strict'
import { agreementMarkerDiameter, loadAppearance } from '../src/plotlyAppearance.ts'

test('agreement sizes are monotonic, zero stays visible, contrast zero gives uniform dots',()=>{
 for (const base of [5,8]) {
  const result=[0,.2,.5,.8,1].map(value=>agreementMarkerDiameter(value,1,1,base))
  assert.ok(result[0]>0)
  assert.ok(result.at(-1)>result[0])
  assert.ok(result.every((value,i)=>i===0||value>=result[i-1]))
  assert.deepEqual([0,.5,1].map(value=>agreementMarkerDiameter(value,0,1,base)),[base,base,base])
  assert.equal(agreementMarkerDiameter(undefined,1,1,base),base)
  assert.equal(agreementMarkerDiameter(1,1,2,base),2*result.at(-1))
 }
 assert.equal(loadAppearance().sizeByAgreement,false)
})
