import test from 'node:test'
import assert from 'node:assert/strict'
import { easeViewport, fitViewportAspect, viewportTargets, viewportHasMotion, resizeMilestones, VIEWPORT_TRANSITION_MS } from '../src/viewportTransition.ts'

test('matches Semantic Studio cubic easing and timing', () => {
  assert.equal(VIEWPORT_TRANSITION_MS, 3000)
  assert.equal(easeViewport(0), 0)
  assert.equal(easeViewport(.25), .0625)
  assert.equal(easeViewport(.5), .5)
  assert.equal(easeViewport(.75), .9375)
  assert.equal(easeViewport(1), 1)
})
test('preserves IDs across changes in order and subsets', () => {
  const source = {xmin:0,xmax:100,ymin:0,ymax:100}
  const target = {xmin:-10,xmax:10,ymin:-10,ymax:10}
  const [frame] = viewportTargets([{x:[1,2,3],y:[4,5,6],customdata:['b','a','other']}], [
    {id:'a',x:5,y:0},{id:'b',x:-5,y:5},
  ], source, target)
  assert.deepEqual(frame.tx,[25,75,3])
  assert.deepEqual(frame.ty,[75,50,6])
  assert.deepEqual(frame.x,[1,2,3])
  assert(frame.found)
})
test('equal scale axes expand without cropping', () => {
  assert.deepEqual(fitViewportAspect({xmin:0,xmax:4,ymin:0,ymax:4}, 800,400),
    {xmin:-2,xmax:6,ymin:0,ymax:4})
})

test('skips an identical or uniformly resized screen layout, but animates a changed layout', () => {
  const source = {xmin:0,xmax:100,ymin:0,ymax:100}
  const target = {xmin:0,xmax:10,ymin:0,ymax:10}
  const traces = [{x:[20,70],y:[40,80],customdata:['a','b']}]
  const unchanged = viewportTargets(traces, [{id:'a',x:2,y:4},{id:'b',x:7,y:8}], source, target)
  assert.equal(viewportHasMotion(unchanged, source), false)
  const changed = viewportTargets(traces, [{id:'a',x:2,y:4},{id:'b',x:6,y:8}], source, target)
  assert.equal(viewportHasMotion(changed, source), true)
})

test('resizing uses exact interpolated bounds and skips absent motion', () => {
  const source = {xmin:0,xmax:100,ymin:0,ymax:100}
  const final = {xmin:-20,xmax:120,ymin:-20,ymax:120}
  assert.deepEqual(resizeMilestones(source,final,4), [
    {xmin:-5,xmax:105,ymin:-5,ymax:105},
    {xmin:-10,xmax:110,ymin:-10,ymax:110},
    {xmin:-15,xmax:115,ymin:-15,ymax:115}, final
  ])
  assert.deepEqual(resizeMilestones(source,source,8), [])
  assert.deepEqual(resizeMilestones(source,final,0), [])
})
