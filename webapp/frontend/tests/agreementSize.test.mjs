import test from 'node:test'
import assert from 'node:assert/strict'
import { agreementMarkerDiameter, loadAppearance, AGREEMENT_PALETTES, PALETTES, labelAgreementColor, labelAgreementColors, labelAgreementMode, labelAgreementColumn, resolveLabelAgreementColumn, agreementHover } from '../src/plotlyAppearance.ts'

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

test('label agreement uses linear HSL desaturation and lightening toward white, preserving hue and the palette endpoint', () => {
  assert.equal(labelAgreementColor('#ff8040', 0), '#ffffff')
  assert.equal(labelAgreementColor('#ff8040', .5), '#e7c7b7')
  assert.equal(labelAgreementColor('#ff8040', 1), '#ff8040')
  for (const palette of Object.values(PALETTES)) {
    for (const base of palette.colors) {
      const channels = text => text.slice(1).match(/../g).map(pair => parseInt(pair, 16))
      const original = channels(base)
      const max = Math.max(...original), min = Math.min(...original)
      const lightness = (max + min) / 2, chroma = max - min
      const saturation = chroma ? chroma / (255 - Math.abs(2 * lightness - 255)) : 0
      assert.deepEqual(channels(labelAgreementColor(base, 0)), [255,255,255])
      for (const score of [.25, .5, .75]) {
        const result = channels(labelAgreementColor(base, score))
        const expectedL = 255 - (255 - lightness) * score
        const expectedChroma = (255 - Math.abs(2 * expectedL - 255)) * saturation * score
        const expectedMin = expectedL - expectedChroma / 2
        // Independent conversion from the original hue's normalized RGB.
        assert.deepEqual(result, original.map(channel => Math.round(expectedMin + (chroma ? (channel - min) / chroma * expectedChroma : 0))))
        assert.ok(Math.abs((Math.max(...result) + Math.min(...result)) / 2 - expectedL) <= .5)
        assert.ok(Math.abs(Math.max(...result) - Math.min(...result) - expectedChroma) <= 1)
      }
      assert.equal(labelAgreementColor(base, 1), base)
      assert.equal(labelAgreementColor(base, undefined), base)
      assert.equal(labelAgreementColor(base, null), base)
      assert.equal(labelAgreementColor(base, NaN), base)
    }
  }
  assert.equal(labelAgreementColor('#ff8040', -1), '#ffffff')
  assert.equal(labelAgreementColor('#ff8040', 2), '#ff8040')
  assert.equal(labelAgreementColor('#000000', .5), '#808080')
  assert.equal(labelAgreementColor('#808080', .5), '#c0c0c0')
  assert.equal(labelAgreementColor('#ffffff', .5), '#ffffff')
})

test('point row mapping uses cached per-point agreement without fading missing values', () => {
  assert.deepEqual(labelAgreementColors('#ff8040', [2, 0, 1, 4, undefined, 0], [0, .5, 1]), [
    '#ff8040', '#ffffff', '#e7c7b7', '#ff8040', '#ff8040', '#ffffff',
  ])
  assert.equal(agreementHover(0), '0%')
  assert.equal(agreementHover(.5), '50%')
  assert.equal(agreementHover(undefined), 'Unavailable')
})

test('combined mode preserves a concrete label column for legend filters and session restore', () => {
  const columns = ['label', 'custom', 'target']
  const encoded = labelAgreementMode('custom')
  assert.equal(labelAgreementColumn(encoded), 'custom')
  assert.equal(resolveLabelAgreementColumn(encoded, columns, 'target', 'label'), 'custom')
  assert.equal(resolveLabelAgreementColumn('label', columns, 'target', 'label'), 'label')
  assert.equal(resolveLabelAgreementColumn('@imste/agreement', columns, 'target', 'label'), 'target')
  assert.equal(resolveLabelAgreementColumn('@imste/agreement', columns, '', 'label'), 'label')
  assert.equal(resolveLabelAgreementColumn('', ['name'], '', ''), '')
  assert.equal(resolveLabelAgreementColumn(labelAgreementMode('label'), [], '', ''), '')
})
