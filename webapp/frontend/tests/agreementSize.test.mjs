import test from 'node:test'
import assert from 'node:assert/strict'
import { agreementMarkerDiameter, loadAppearance, AGREEMENT_PALETTES } from '../src/plotlyAppearance.ts'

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

test('all continuous agreement palettes increase in perceptual luminance',()=>{
 const luminance=hex=>{
  const rgb=hex.slice(1).match(/../g).map(c=>parseInt(c,16)/255).map(c=>c<=.04045?c/12.92:((c+.055)/1.055)**2.4)
  return .2126*rgb[0]+.7152*rgb[1]+.0722*rgb[2]
 }
 for(const palette of Object.values(AGREEMENT_PALETTES)){
  const values=palette.colors.map(luminance)
  assert.ok(values.every((v,i)=>i===0||v>values[i-1]),palette.label)
 }
})
